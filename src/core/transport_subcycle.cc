/* transport_subcycle.cc - implementation of transport (RT + CR) subcycling
 *
 * Flux exchange uses the standard code_block_xchange pattern with a transport-only
 * core function. This correctly handles cross-domain interactions via MPI.
 * The tree walk is repeated each sub-step (future optimization: cache neighbor lists).
 *
 * Written by Mike Grudic for GIZMO.
 */

#include <mpi.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <atomic>
#include <limits>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "timestep_control.h"
#include "../gravity/forcetree.h"
#include "../system/gpu_particles_arena.h"
#include "../mesh/kernel.h"
#include "../mesh/neighbor_list.h"
#include "../hydro/hydro_structs.h"
#include "../hydro/compute_finitevol_faces_functions.h"
#include "../hydro/hydro_pair_types.h"
#ifdef CBE_INTEGRATOR_RADIATION
#include "../radiation/rt_functions.h"
#endif
extern void hydro_evaluate_gpu(struct particle_data *, struct gas_cell_data *,
                               int, int *, int, int64_t *, int *, int64_t, void *, int, double *,
                               struct transport_substep_pair_geom *, int64_t, struct transport_level_rows,
                               int, int, bool (*)(void *) = nullptr, void * = nullptr);
extern int  hydro_substep_default_space_is_host(void);
extern void hydro_substep_dev_cache_acquire(int, int, long long, int, int64_t, int, const int *, const int64_t *, const int *, int *, int64_t, size_t);
extern int  hydro_substep_dev_cache_can_run_first_compact(int, int64_t);
extern int  hydro_substep_dev_cache_can_pack_first_device_only(int, int, int, int);
extern int  hydro_substep_dev_cache_pack_first(struct particle_data *, struct gas_cell_data *, int, int, int,
                                               const int *, int, const int64_t *, const int *, bool, bool, bool &);
extern void hydro_substep_dev_cache_sync_cells(struct particle_data *, struct gas_cell_data *,
                                               int, int, int, const int *, int, int,
                                               int, const int *, int, int, int);
extern int  hydro_substep_dev_cache_can_prepack_kick(int);
extern void hydro_substep_dev_cache_prepack_row(int, int, const struct particle_data *, const struct gas_cell_data *);
extern void hydro_substep_dev_cache_mark_cpu_kicked(int, int);
extern bool hydro_substep_dev_cache_release(void);
extern void hydro_substep_dev_cache_clear_uploaded_csr(void);
extern int  hydro_substep_dev_cache_is_cells_active(void);
extern int  hydro_substep_dev_cache_needs_full_ghosts_early(int, int64_t, int, int, int);
extern void hydro_substep_dev_cache_set_direct_ghost_recv(int);
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
extern int  hydro_substep_dev_cache_can_pack_ghosts_device(void);
#endif
extern int  hydro_substep_dev_cache_unpack_ghosts_direct(const int *, const char *, int, size_t);
extern int  hydro_substep_dev_cache_pack_ghosts_device(const int *, char *, int, size_t);
extern int  hydro_substep_dev_cache_unpack_ghosts_device(const int *, const char *, int, size_t, const int *, int);
extern int  hydro_substep_dev_cache_flush_ghosts_to_host(struct gas_cell_data *, int, int);
extern "C" void hydro_substep_zero_ghost_wakeup_gpu(int, int, int, int);
extern "C" int  transport_subcycle_check_active_subseq_gpu(const int *, int, const int *, int, int *, int *);
int transport_subcycle_check_kept_alive_gpu(const int *, int, int &);
bool transport_subcycle_check_resident_active_subseq(const int *, int, const int *, int, int &, int &);
extern "C" int  transport_subcycle_check_ghosts_eligible_gpu(int, int, int *);
extern "C" int  transport_subcycle_prune_csr_gpu(int, int, int64_t, int *, int64_t *, int *, struct gpu_neighbor_list_t *, int *, int64_t *);
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE
extern int  transport_restore_tier1_pack_device(const int *, char *, int, size_t);
extern int  transport_restore_tier1_unpack_device(const int *, const char *, int, size_t, const int *, int);
extern int  transport_restore_tier2_pack_device(const int *, char *, int, size_t);
extern int  transport_restore_tier2_unpack_device(const int *, const char *, int, size_t, const int *, int);
#elif defined(TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_FULL)
extern int  transport_restore_full_pack_device(const int *, char *, int, size_t);
extern int  transport_restore_full_unpack_device(const int *, const char *, int, size_t, const int *, int);
#endif
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_DELTA
extern int  transport_restore_delta_pack_device(const int *, char *, int, size_t);
extern int  transport_restore_delta_unpack_device(const int *, const char *, int, size_t, const int *, int);
#endif
extern int  transport_substep_generic_ghost_pack_device(const int *, char *, int, size_t);
extern int  transport_substep_generic_ghost_unpack_device(const int *, const char *, int, size_t, const int *, int);
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
extern int  transport_gradient_ghost_pack_device(const int *, char *, int, size_t);
extern int  transport_gradient_ghost_unpack_device(const int *, const char *, int, size_t, const int *, int);
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
extern int  transport_level_tdt_pack_device(const int *, char *, int, size_t);
extern int  transport_level_tdt_unpack_device(const int *, const char *, int, size_t, const int *, int);
extern int  transport_level_stride_pack_device(const int *, char *, int, size_t);
extern int  transport_level_stride_unpack_device(const int *, const char *, int, size_t, const int *, int);
extern int transport_level_precompute_own_tdt_gpu(const int *, int);
extern int transport_level_gpu_begin(const int *, const int64_t *, const int *, int, int64_t, int, const struct gpu_neighbor_list_t *, int);
extern int transport_level_gpu_needs(int, int *, int *, int);
extern int transport_level_gpu_copy_steps(double *, double *);
extern int transport_level_gpu_copy_needs(int *);
extern int transport_level_gpu_init_strides(int, int, int, int, int = 0, uint64_t = 0ULL);
static int g_tsub_tdt_precomputed_in_restore = 0;
static int g_tsub_prune_vote_deferred = 0;
static int g_tsub_prune_any_active_local = 0;
static int g_tsub_prune_failed_local = 0;
static double transport_level_own_step(int i, double dt_i);
extern int transport_level_gpu_export_strides(const int *, int *, bool, bool, int *exported_rows = nullptr);
struct TransportLevelScheduleSummary {
    int class_counts[16];
    int k_min_local;
    int is_unsorted;
};
extern int transport_level_gpu_summarize_schedule(int, int, struct TransportLevelScheduleSummary *);
extern bool transport_level_gpu_tagged_strides(const uint64_t **, uint32_t *, int *);
extern const int *transport_level_gpu_sorted_active(void);
extern bool transport_level_gpu_copy_sorted_host(int, int *, int64_t *, int64_t *);
extern bool transport_level_gpu_copy_class_pair_ends(const int *, int, int64_t *);
extern void transport_level_gpu_record_last_subcycle_work(int n_sub, int sentinel, int n_gas, bool uniform_all = false);
extern int transport_level_gpu_smooth(int *, const int *, int *, bool, bool,
                                      int = 0, int = 0, struct TransportLevelScheduleSummary * = nullptr, int * = nullptr);
extern void transport_level_gpu_end(const int *, int64_t);
extern bool transport_level_gpu_sort_rows(const int *, int, int *, int64_t *, int64_t *,
                                          int64_t *class_pair_end_out = nullptr);
#endif
extern void transport_subcycle_gpu_finish_setup(void);
extern void transport_substep_async_drain(const char *);
#if defined(OTH_P0_SCOREBOARD) && defined(TSUB_CR_GPU_PIPELINE_ELIGIBLE) && defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS)
void transport_gradient_cr_small_route_report();
#endif
extern void transport_substep_kick_init_causal_trace(void);
extern void transport_substep_kick_note_causal_round(void);
extern void transport_substep_kick_report_causal_window(unsigned long long topo_calls);
#if defined(TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE) && defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
extern bool transport_substep_wire_census_enabled(void);
extern void transport_substep_note_skipped_wire_producer(int n_act, bool stop, bool host_path);
#endif
extern int  transport_substep_kick_hbm_is_active(void);
extern int  transport_substep_kick_hbm_prepare(struct particle_data *, struct gas_cell_data *, const int *, int, unsigned,
                                               const struct transport_level_rows *levels_opt = nullptr);
extern int  transport_substep_kick_hbm_run(struct particle_data *, struct gas_cell_data *, int, double, struct transport_level_rows, int, int, int overlap_c_max = -1);
extern int  transport_substep_kick_prepare_round(int, int, int, const struct transport_substep_pair_geom *, int64_t);
extern int  transport_substep_kick_hbm_flush_and_release(struct particle_data *, struct gas_cell_data *);
extern int  transport_substep_kick_dual_stream_finish_async(const struct ghost_compact_record *);
extern int  transport_substep_kick_hbm_try_pack_ghost(int, char *, size_t);
extern void transport_substep_kick_hbm_ensure_host_export(void);
#ifdef TRANSPORT_SUBSTEP_KICK_INPLACE_GPU
extern int transport_substep_kick_inplace_gpu_prepare(const int *, int, int, int can_borrow_dev_csr = 0);
extern int transport_subcycle_kick_inplace_gpu(int, double, struct transport_level_rows, int, int,
                                               int async_next_class = -1, size_t async_rb = 0);
extern void transport_substep_kick_inplace_gpu_invalidate(void);
extern int transport_substep_kick_inplace_gpu_is_valid(void);
#endif

#ifdef TRANSPORT_SUBCYCLE

#include "transport_subcycle.h"
#include "../mesh/ghost_symlist_lifecycle.h"   /* gizmo_gradients_prep_symlist (topology build) */
#include "../mesh/ghost_writeback.h"
#include "../domain/gpu_domain.h"
#include "../mesh/ghost_writeback_ops.h"
#include "../mesh/mode_b_local_walker.h"

static unsigned long long g_tsub_diag_topo_calls = 0;
static unsigned long long g_tsub_diag_topo_smooth_rounds = 0;
struct TsubTopoDiag {
    double symlist = 0, lvl_begin = 0, tdt_exch = 0, smooth_gpu = 0;
    double smooth_mpi = 0, sort_rows = 0, plan_build = 0, finish = 0;
    long long single_cls = 0;
};
static TsubTopoDiag g_tsub_topo_diag;
enum TsubReuseRejection {
    TSUB_REJECT_IDENTITY,
    TSUB_REJECT_GEOMETRY,
    TSUB_REJECT_TIME,
    TSUB_REJECT_COUNTS,
    TSUB_REJECT_LIVE_POOL,
    TSUB_REJECT_ACTIVE,
    TSUB_REJECT_RESTORE,
    TSUB_REJECT_SETUP_STOP,
    TSUB_REJECT_N
};
struct TsubReuseDiag {
    unsigned long long ok = 0, miss = 0, miss_wind = 0, miss_unkept = 0, refresh_failed = 0, prune_failed = 0;
    unsigned long long no_scan = 0;
    unsigned long long delta_act = 0, delta_all = 0;
    unsigned long long rejected[TSUB_REJECT_N] = {};
    double subseq = 0, restore = 0, allred = 0, t1 = 0;
    double t2_plan = 0, t2_run = 0, full_ref = 0, prune = 0, fresh = 0;
};
static TsubReuseDiag g_tsub_reuse_diag;
static int g_kept_topo_invalidated_by_wind = 0;

static void transport_subcycle_topo_diag_print(void)
{
    if(ThisTask != 0 || g_tsub_diag_topo_calls % 100 != 0) {return;}
    printf("..tsub_topo split (rank0, cum s, calls=%lld): symlist=%.2f lvl_begin=%.2f tdt_exch=%.2f smooth_gpu=%.2f smooth_mpi=%.2f sort_rows=%.2f plan_build=%.2f finish=%.2f | single_cls=%lld\n",
           (long long)g_tsub_diag_topo_calls, g_tsub_topo_diag.symlist,
           g_tsub_topo_diag.lvl_begin, g_tsub_topo_diag.tdt_exch,
           g_tsub_topo_diag.smooth_gpu, g_tsub_topo_diag.smooth_mpi,
           g_tsub_topo_diag.sort_rows, g_tsub_topo_diag.plan_build,
           g_tsub_topo_diag.finish, g_tsub_topo_diag.single_cls);
    printf("..tsub_reuse split (rank0, cum s): ok=%llu miss=%llu [wind=%llu unkept=%llu] subseq=%.3f restore=%.3f allred=%.3f t1=%.3f t2_plan=%.3f t2_run=%.3f full_ref=%.3f prune=%.3f fresh=%.3f no_scan=%llu d_act=%llu d_all=%llu\n",
           g_tsub_reuse_diag.ok, g_tsub_reuse_diag.miss,
           g_tsub_reuse_diag.miss_wind, g_tsub_reuse_diag.miss_unkept,
           g_tsub_reuse_diag.subseq,
           g_tsub_reuse_diag.restore, g_tsub_reuse_diag.allred, g_tsub_reuse_diag.t1,
           g_tsub_reuse_diag.t2_plan, g_tsub_reuse_diag.t2_run,
           g_tsub_reuse_diag.full_ref, g_tsub_reuse_diag.prune, g_tsub_reuse_diag.fresh,
           g_tsub_reuse_diag.no_scan, g_tsub_reuse_diag.delta_act, g_tsub_reuse_diag.delta_all);
    const auto &r = g_tsub_reuse_diag;
    const auto &why = r.rejected;
    printf("..tsub_reuse rejects (any rank, cum calls): identity=%llu geometry=%llu time=%llu counts=%llu live_pool=%llu active=%llu restore=%llu stop=%llu refresh=%llu prune=%llu\n",
           why[TSUB_REJECT_IDENTITY], why[TSUB_REJECT_GEOMETRY], why[TSUB_REJECT_TIME],
           why[TSUB_REJECT_COUNTS], why[TSUB_REJECT_LIVE_POOL], why[TSUB_REJECT_ACTIVE],
           why[TSUB_REJECT_RESTORE], why[TSUB_REJECT_SETUP_STOP], r.refresh_failed, r.prune_failed);
    fflush(stdout);
}

/* The first sub-step's pair evaluation can raise wake-ups on neighbours that are ghost
   copies; their owners take the largest, as after the hydro pass. */
GHOST_WRITEBACK_BUNDLE_BEGIN(transport_substep)
    GHOST_WRITEBACK_PARTICLE_MAX(wakeup)
GHOST_WRITEBACK_BUNDLE_END(transport_substep)

/* The sub-steps run on the topology the hydro pass already built -- its active-gas list, its
 * gas ghost pool and its shared symmetric list -- whenever nothing between the end of
 * hydro_force and the sub-step loop could have changed it.
 *
 * What runs in that window, and what each may change:
 *   second half-kick, DM heating ............ values only (positions and h do not move)
 *   sink accretion .......................... values; a swallow zeroes gas mass in place
 *                                             (ghost_exchange_gas_eligibility_changed)
 *   wind spawning, rearrange_particle_sequence  particle membership/order (supply identity
 *                                             epoch, and NumPart)
 *   FoF ..................................... reorders particles: never kept on a FoF step
 *   RT source injection, RT chemistry ....... values; may import and clean up a pool of
 *                                             its own, which the parked one is immune to
 *   special (reflecting/outflow) boundaries and GR excision move or remove particles in the
 *   window, so those builds never keep; non-GR apply_excision only zeroes mass in place and
 *   signals ghost_exchange_gas_eligibility_changed when a gas cell is actually excised.
 * A new routine placed in that window must be added here and signalled, or the kept topology
 * is unsafe.
 *
 * The CSR owns its device storage across the park window. Host fallback lists and active
 * row IDs use heap storage so they can outlive the working pool's stack discipline. */
static struct {
    int kept, parked, num_local, num_gas_local;
    long long identity_epoch, eligibility_epoch;
    uint64_t geometry_epoch;
    integertime time;
} g_kept_topology = {};

/* The corridor builds its row list by stable selection from the host active
 * publication. In this window the host publication can only be replaced by
 * a step or layout change, or grow through a particle append. */
static struct {
    const int *active;
    size_t count;
    uint64_t layout;
    long long step, identity, eligibility;
    long tree, hmax;
    const int *rows;
    int row_count;
} g_kept_host_rows = {};

static struct {
    const int *active_ids;
    int active_count;
    uint64_t layout;
    long long step, identity, eligibility;
    integertime time;
    long tree, hmax;
    const int *kept_d_active;
    int kept_count;
    uint64_t row_order;
    bool all_gas_eligible;
} g_kept_native_rows = {};

/* The kept CSR owns the device rows. This lease owns only the optional host
 * reservation and identifies the exact row ordering it can materialize. */
static struct {
    int *reserved;
    size_t bytes;
    const int *device_rows;
    int count;
    uint64_t order;
    bool sorted_on_device;
    bool gpu_sorted;
    bool any_reordered;
} g_transport_rows = {};

static int64_t g_level_class_pair_end[16] = {};
static bool g_level_class_pair_end_valid = false;
static std::vector<int64_t> g_transport_pair_starts;

enum class TransportHostRows {Subsequence, Timestep, Prune, Refresh, LevelHost, LevelSchedule, LazyPackFirst, LazyMirrorDirty, LazyFallback, Count};
static uint64_t g_transport_host_reads[(int)TransportHostRows::Count] = {};
static uint64_t g_transport_host_bytes = 0;
static uint64_t g_transport_device_keeps = 0, g_transport_empty_keeps = 0;

static void transport_release_symmetric_list()
{
    free(g_transport_rows.reserved);
    g_transport_rows = {};
    g_level_class_pair_end_valid = false;
    gizmo_sym_neighbor_list_free();
}

static bool transport_row_lease_matches(const gpu_neighbor_list_t &csr, uint64_t order)
{
    return order && g_transport_rows.order == order && csr.d_active && csr.d_active == g_transport_rows.device_rows
        && csr.num_active == g_transport_rows.count && csr.num_active == gizmo_sym_num_active;
}

static int *transport_host_row_reserve()
{
    const auto &csr = gizmo_sym_neighbor_list_device;
    const bool owner_ok = g_transport_rows.sorted_on_device
        ? (g_transport_rows.device_rows != nullptr && g_transport_rows.count == gizmo_sym_num_active)
        : transport_row_lease_matches(csr, g_transport_rows.order);
    if(!g_transport_rows.reserved || !owner_ok
       || (size_t)gizmo_sym_num_active * sizeof(int) > g_transport_rows.bytes) {
        gizmo_request_controlled_stop(7302, "transport host rows lost their retained device owner",
                                      __FILE__, __LINE__, __FUNCTION__);
        return nullptr;
    }
    return g_transport_rows.reserved;
}

static void transport_publish_host_rows(TransportHostRows site)
{
    const size_t bytes = (size_t)gizmo_sym_num_active * sizeof(int);
    gizmo_sym_active_indices = g_transport_rows.reserved;
    g_transport_rows.reserved = nullptr;
    g_transport_rows.sorted_on_device = false;
    gizmo_sym_active_indices_on_heap = 1;
    gizmo_sym_active_heap_bytes = g_transport_rows.bytes;
    gizmo_kept_list_grow((long long)gizmo_sym_active_heap_bytes);
    OTH_HOST_ACQ_IF(bytes > 0);
    OTH_HOT_DEP_IF(bytes > 0);
    ++g_transport_host_reads[(int)site];
    g_transport_host_bytes += bytes;
}

static bool transport_require_host_rows(TransportHostRows site)
{
    if(gizmo_sym_num_active == 0 || gizmo_sym_active_indices) {return true;}
    int *rows = transport_host_row_reserve();
    if(!rows) {return false;}
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    if(g_transport_rows.sorted_on_device) {
        transport_substep_async_drain("tsub_sorted_host_materialize");
        try {
            g_transport_pair_starts.resize((size_t)gizmo_sym_num_active);
        } catch(const std::bad_alloc &) {
            gizmo_request_controlled_stop(7302, "transport host rows OOM resizing sorted pair starts",
                                          __FILE__, __LINE__, __FUNCTION__);
            return false;
        }
        if(!transport_level_gpu_copy_sorted_host(gizmo_sym_num_active, rows,
                                                 gizmo_sym_csr_offsets(), g_transport_pair_starts.data())) {
            g_transport_pair_starts.clear();
            return false;
        }
        transport_publish_host_rows(site);
        return true;
    }
#endif
    if(!gizmo_gpu_copy_from_device_staged(rows, g_transport_rows.device_rows,
                                          (size_t)gizmo_sym_num_active * sizeof(int))) {return false;}
    transport_publish_host_rows(site);
    return true;
}

static int g_transport_substep_flush_failed = 0;
static bool g_tsub_inactive_grads_certified = false;

bool transport_subcycle_require_host_rows(void)
{
    return transport_require_host_rows(TransportHostRows::LazyFallback);
}

bool transport_subcycle_rows_sorted_on_device(void)
{
    return g_transport_rows.sorted_on_device;
}

static inline void transport_mark_hbm_mirror_dirty_rows(int count)
{
    if(count <= 0 || !tsub_hbm_mirror_is_valid()) {return;}
    if(!gizmo_sym_active_indices && !transport_require_host_rows(TransportHostRows::LazyMirrorDirty)) {
        g_transport_substep_flush_failed = 1;
        return;
    }
    tsub_hbm_mirror_mark_dirty_list(gizmo_sym_active_indices, count);
}

/* Logical CSR offsets index pair caches. The optional row starts index the
 * unchanged canonical neighbor array. */
const int64_t *transport_subcycle_pair_starts(void)
{
    return g_transport_pair_starts.empty() ? nullptr : g_transport_pair_starts.data();
}

static int g_substep_run_on_host = 0;
static int g_substep_kick_run_on_host = 0;
static int g_substep_ghosts_compact_only = 0;
static int g_substep_cache_acquired_for_step = 0;

#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE
/* Two-tier compact ghost restore for transport_subcycle_reuse_kept_topology():
 * SSOT POD payload structs and KOKKOS_INLINE_FUNCTION pack/unpack helpers live in
 * hydro/hydro_pair_types.h so host staging and GPU-direct MPI share bit-identical wire layouts. */
static size_t transport_restore_tier1_bytes(void)
{
    return sizeof(struct transport_restore_tier1_payload);
}

static void transport_restore_tier1_pack(int index, char *dst)
{
    struct transport_restore_tier1_payload rec;
    transport_restore_tier1_pack_one(P, CellP, N_gas, index, rec);
    memcpy(dst, &rec, sizeof(rec));
}

static void transport_restore_tier1_unpack(int index, const char *src)
{
    struct transport_restore_tier1_payload rec;
    memcpy(&rec, src, sizeof(rec));
    transport_restore_tier1_unpack_one(P, CellP, All.Ti_Current, index, rec);
}

static size_t transport_restore_tier2_bytes(void)
{
    return sizeof(struct transport_restore_tier2_payload);
}

static void transport_restore_tier2_pack(int index, char *dst)
{
    struct transport_restore_tier2_payload rec;
    transport_restore_tier2_pack_one(P, CellP, N_gas, index, rec);
    memcpy(dst, &rec, sizeof(rec));
}

static void transport_restore_tier2_unpack(int index, const char *src)
{
    struct transport_restore_tier2_payload rec;
    memcpy(&rec, src, sizeof(rec));
    transport_restore_tier2_unpack_one(P, CellP, index, rec);
}

static int transport_restore_inactive_filter(int slot, const void *vctx)
{
    (void)vctx;
    if(slot < 0 || slot >= NumPart || P[slot].Type != 0) {return 0;}
    const int tb = P[slot].TimeBin;
    if(tb < 0 || tb >= TIMEBINS) {return 0;}
    return !TimeBinActive[tb] ? 1 : 0;
}
#elif defined(TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_FULL)
static size_t transport_restore_full_bytes(void)
{
    return sizeof(struct transport_restore_full_payload);
}

static void transport_restore_full_pack(int index, char *dst)
{
    struct transport_restore_full_payload rec;
    transport_restore_full_pack_one(P, CellP, N_gas, index, rec);
    memcpy(dst, &rec, sizeof(rec));
}

static void transport_restore_full_unpack(int index, const char *src)
{
    struct transport_restore_full_payload rec;
    memcpy(&rec, src, sizeof(rec));
    transport_restore_full_unpack_one(P, CellP, All.MaxPartGas, All.Ti_Current, index, rec);
}
#endif /* TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE */

#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_DELTA
static size_t transport_restore_delta_bytes(void)
{
    return sizeof(struct transport_restore_delta_payload);
}

static void transport_restore_delta_pack(int index, char *dst)
{
    struct transport_restore_delta_payload rec;
    transport_restore_delta_pack_one(P, CellP, N_gas, index, rec);
    memcpy(dst, &rec, sizeof(rec));
}

static void transport_restore_delta_unpack(int index, const char *src)
{
    struct transport_restore_delta_payload rec;
    memcpy(&rec, src, sizeof(rec));
    transport_restore_delta_unpack_one(P, CellP, All.MaxPartGas, All.Ti_Current, index, rec);
}

static int transport_restore_active_filter(int slot, const void *vctx)
{
    (void)vctx;
    if(slot < 0 || slot >= NumPart || P[slot].Type != 0) {return 0;}
    const int tb = P[slot].TimeBin;
    if(tb < 0 || tb >= TIMEBINS) {return 0;}
    return TimeBinActive[tb] ? 1 : 0;
}
#endif /* TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_DELTA */

/* Maximum compact record size exchanged over the corridor plan during transport
 * subcycling (covers both ghost restore and round-0 gradient refresh). */
size_t transport_subcycle_restore_max_bytes(void)
{
    size_t max_b = 0;
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE
    const size_t t1 = transport_restore_tier1_bytes();
    const size_t t2 = transport_restore_tier2_bytes();
    max_b = (t1 > t2) ? t1 : t2;
#elif defined(TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_FULL)
    max_b = transport_restore_full_bytes();
#endif
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_DELTA
    const size_t db = transport_restore_delta_bytes();
    if(db > max_b) {max_b = db;}
#endif
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
    const size_t gb = transport_gradient_ghost_record_bytes_ssot();
    if(gb > max_b) {max_b = gb;}
#endif
    return max_b;
}

static int transport_subcycle_keep_allowed(void)
{
#if defined(BOX_DEFINED_SPECIAL_XYZ_BOUNDARY_CONDITIONS_ARE_ACTIVE) || (defined(PARTICLE_EXCISION) && defined(GENERAL_RELATIVITY))
    return 0;
#endif
#if (defined(SINK_PARTICLES) || defined(GALSF_SUBGRID_WINDS)) && defined(FOF)
    if(All.Time >= All.TimeNextOnTheFlyFoF) {return 0;}
#endif
    return 1;
}

int transport_subcycle_keep_wanted(void)
{
    const int wanted = transport_subcycle_keep_allowed();
    g_kept_host_rows = {};
    g_kept_native_rows = {};
    StepActiveDeviceView active;
    if(wanted) {
        if(step_borrow_active_device(active)) {
            g_kept_native_rows.active_ids = active.ids;
            g_kept_native_rows.active_count = active.count;
            g_kept_native_rows.layout = active.layout.generation;
            g_kept_native_rows.step = active.step;
            g_kept_native_rows.time = active.time;
            g_kept_native_rows.tree = force_treebuild_generation();
            g_kept_native_rows.hmax = force_hmax_refresh_generation();
            ghost_exchange_topology_stamp(&g_kept_native_rows.identity, &g_kept_native_rows.eligibility);
        } else if(ActiveParticleList.data()) {
            g_kept_host_rows.active = ActiveParticleList.data();
            g_kept_host_rows.count = ActiveParticleList.size();
            g_kept_host_rows.layout = particle_arena::layout_stamp().generation;
            g_kept_host_rows.step = All.NumCurrentTiStep;
            g_kept_host_rows.tree = force_treebuild_generation();
            g_kept_host_rows.hmax = force_hmax_refresh_generation();
            ghost_exchange_topology_stamp(&g_kept_host_rows.identity, &g_kept_host_rows.eligibility);
        }
    }
    return wanted;
}

static int *transport_device_csr_neighbors()
{
    const auto &dev = gizmo_sym_neighbor_list_device;
    return (dev.num_active == gizmo_sym_num_active && dev.total_pairs == gizmo_sym_neighbor_list.total_pairs)
        ? dev.neighbors : nullptr;
}

/* End of hydro_force: take over the shared list and the pool instead of freeing them.
 * Collective (every rank reaches the hydro epilogue). Returns 1 if kept. */
int transport_subcycle_keep_topology(void)
{
    if(!transport_subcycle_keep_allowed()) {return 0;}
    /* Lazy lists own their offsets and pairs in the device CSR. Eager fallback
     * lists must have made the collective heap admission at build time. */
    const auto &dev = gizmo_sym_neighbor_list_device;
    const bool lazy = !gizmo_sym_neighbor_list.offsets && dev.offsets;
    size_t csr_keep_cap = 256ULL * 1024 * 1024;
    {
        size_t free_b = 0, total_b = 0;
        if(GizmoRanksPerGpu > 0 && gizmo_gpu_device_memory(&free_b, &total_b) && total_b > 0) {
            const size_t reserve = std::min<size_t>(19ULL << 30, (total_b / 64ULL) * 19ULL);
            const size_t budget = total_b - reserve;
            const size_t used = total_b - std::min(total_b, free_b);
            if(used < budget) {
                const size_t per_rank_room = (budget - used) / (size_t)GizmoRanksPerGpu;
                const size_t scaled = std::min<size_t>(2ULL << 30, per_rank_room / 4ULL);
                if(scaled > csr_keep_cap) {csr_keep_cap = scaled;}
            }
        }
    }
    const bool device_fits = gpu_ngb_list_storage_bytes(dev) <= csr_keep_cap;
    const int need_pool = (NTask > 1 && gizmo_sym_any_active_global) ? 1 : 0;
    const size_t active_bytes = (size_t)gizmo_sym_num_active * sizeof(int);
    const uint64_t row_order = gizmo_hydro_corridor_deferred_transport_order();
    const bool deferred = row_order && lazy && dev.d_active && dev.num_active == gizmo_sym_num_active;
    const bool heap_copy_needed = active_bytes && !deferred && gizmo_sym_active_indices && !gizmo_sym_active_indices_on_heap;
    int *active_heap = heap_copy_needed ? (int *)malloc(active_bytes) : gizmo_sym_active_indices;
    const bool got = (deferred || !active_bytes || active_heap) && device_fits && (lazy || gizmo_sym_neighbor_list.on_heap)
                   && (!need_pool || ghost_pool_is_live());
    StepControlReduction keep{};
    keep.max[0] = !got;
    gizmo_reduce_step_control(keep);
    if(keep.max[0] || keep.stop) {
        if(heap_copy_needed) {free(active_heap);}
        gizmo_kept_list_note_refused((long long)active_bytes);
        return 0;
    }
    if(deferred) {
        g_transport_rows = {gizmo_hydro_corridor_take_transport_row_reserve(), active_bytes,
                            dev.d_active, gizmo_sym_num_active, row_order, false, false, false};
        ++g_transport_device_keeps;
    } else if(heap_copy_needed) {
        memcpy(active_heap, gizmo_sym_active_indices, active_bytes);
        myfree(gizmo_sym_active_indices);
        gizmo_sym_active_indices = active_heap;
        gizmo_sym_active_indices_on_heap = 1;
        gizmo_sym_active_heap_bytes = active_bytes;
        gizmo_kept_list_grow((long long)active_bytes);
    } else if(!active_bytes && gizmo_sym_active_indices && !gizmo_sym_active_indices_on_heap) {
        myfree(gizmo_sym_active_indices);
        gizmo_sym_active_indices = nullptr;
    }
    if(!active_bytes && !gizmo_sym_active_indices) {++g_transport_empty_keeps;}
    if(need_pool && !ghost_pool_park()) {
        gizmo_fatal_hard_exit_reviewed(90009004,
            "transport_subcycle_keep_topology: ghost_pool_park failed after collective admission",
            __FILE__, __LINE__, __FUNCTION__);
    }
    g_kept_topology.parked = need_pool;
    g_kept_topology.num_local = NumPart; g_kept_topology.num_gas_local = N_gas;
    ghost_exchange_topology_stamp(&g_kept_topology.identity_epoch, &g_kept_topology.eligibility_epoch);
    g_kept_topology.geometry_epoch = gizmo_sym_geometry_epoch();
    g_kept_topology.time = All.Ti_Current;
    /* Sink swallows now notify eligibility_epoch on every rank (including remote gas owners
     * via MPI_Allreduce and apply_fn); grain backreaction remains guarded until audited. */
    const bool eligibility_proven = gizmo_sym_all_active_gas_eligible;
    if(dev.num_active == gizmo_sym_num_active && (gizmo_sym_num_active == 0 || dev.d_active)) {
        g_kept_native_rows.kept_d_active = dev.d_active;
        g_kept_native_rows.kept_count = gizmo_sym_num_active;
        g_kept_native_rows.row_order = deferred ? row_order : 0;
        g_kept_native_rows.all_gas_eligible = eligibility_proven;
    } else {
        g_kept_native_rows = {};
    }
#if defined(GRAIN_FLUID) && defined(GRAIN_BACKREACTION)
    if(eligibility_proven && gizmo_sym_num_active == 0) {
#else
    if(eligibility_proven) {
#endif
        g_kept_host_rows.rows = gizmo_sym_active_indices;
        g_kept_host_rows.row_count = gizmo_sym_num_active;
    }
    g_kept_topology.kept = 1;
    return 1;
}

/* Collective: called on every rank uniformly right after a rank-uniform sequence
 * mutation (e.g. spawn_sink_wind_feedback -> rearrange_particle_sequence) that
 * almost always invalidates identity_epoch, skipping the near-guaranteed-fail
 * reuse_kept_topology() scan and 12-flag Allreduce. */
void transport_subcycle_invalidate_kept_topology(void)
{
    if(!g_kept_topology.kept) {return;}
    g_kept_topology.kept = 0;
    g_kept_topo_invalidated_by_wind = 1;
    g_kept_host_rows = {};
    g_kept_native_rows = {};
    g_substep_ghosts_compact_only = 0;
    ghost_pool_discard_parked();
    transport_release_symmetric_list();
}

/* Collective. 1 = the kept topology is live again with current ghost values; 0 = it was
 * dropped (or there was none) and the caller builds a fresh one.
 *
 * Eligibility-only changes (gas mass zeroed in place by apply_excision or sink_swallow_and_kick_loop,
 * with identity_epoch / NumPart / N_gas unchanged) only shrink the eligible gas set and never move or
 * add particles. Instead of throwing away the kept ghost pool and rebuilding the symmetric neighbor
 * list from scratch, we verify that the surviving active gas cells form an exact subsequence of the
 * kept active list, refresh ghost values (bringing P[j].Mass == 0 to ghosts), and compact out dead
 * (Mass <= 0) rows and neighbor entries in place — bit-for-bit identical to a fresh rebuild. */
static int transport_subcycle_reuse_kept_topology(void)
{
    if(!g_kept_topology.kept) {
        g_tsub_reuse_diag.miss++;
        if(g_kept_topo_invalidated_by_wind) {g_tsub_reuse_diag.miss_wind++;}
        else {g_tsub_reuse_diag.miss_unkept++;}
        g_kept_topo_invalidated_by_wind = 0;
        return 0;
    }   /* same on every rank: keeping was collective */
    g_kept_topo_invalidated_by_wind = 0;
    g_kept_topology.kept = 0;
    const double subseq_t0 = my_second();
    long long identity = 0, eligibility = 0;
    ghost_exchange_topology_stamp(&identity, &eligibility);
    unsigned int rejected = 0;
    if(identity != g_kept_topology.identity_epoch) {rejected |= 1u << TSUB_REJECT_IDENTITY;}
    if(g_kept_topology.geometry_epoch != gizmo_sym_geometry_epoch()) {rejected |= 1u << TSUB_REJECT_GEOMETRY;}
    if(g_kept_topology.time != All.Ti_Current) {rejected |= 1u << TSUB_REJECT_TIME;}
    if(NumPart != g_kept_topology.num_local || N_gas != g_kept_topology.num_gas_local) {rejected |= 1u << TSUB_REJECT_COUNTS;}
    if(ghost_pool_is_live()) {rejected |= 1u << TSUB_REJECT_LIVE_POOL;}
    int ok = (rejected == 0);
    int local_pruned = 0;
    StepActiveDeviceView active;
    const auto &device_csr = gizmo_sym_neighbor_list_device;
    const bool native_active = ok && step_borrow_active_device(active);
    const auto host = g_kept_host_rows;
    const auto native_kept = g_kept_native_rows;
    g_kept_host_rows = {};
    g_kept_native_rows = {};
    if(g_transport_rows.reserved && !transport_row_lease_matches(device_csr, native_kept.row_order)) {ok = 0;}
    const bool checked_host = ok && !native_active && host.active
        && host.active == ActiveParticleList.data() && host.count == ActiveParticleList.size()
        && host.step == All.NumCurrentTiStep && host.layout == particle_arena::layout_stamp().generation
        && host.identity == identity && host.eligibility == eligibility
        && host.tree == force_treebuild_generation() && host.hmax == force_hmax_refresh_generation()
        && host.rows == gizmo_sym_active_indices && host.row_count == gizmo_sym_num_active;
    const bool native_stamp_matches = ok && native_active && native_kept.all_gas_eligible
        && native_kept.active_ids == active.ids && native_kept.active_count == active.count
        && native_kept.layout == active.layout.generation && native_kept.step == active.step
        && native_kept.time == active.time && native_kept.identity == identity
        && native_kept.eligibility == eligibility
        && native_kept.tree == force_treebuild_generation() && native_kept.hmax == force_hmax_refresh_generation()
        && device_csr.num_active == gizmo_sym_num_active
        && native_kept.kept_d_active == device_csr.d_active && native_kept.kept_count == gizmo_sym_num_active;
#if defined(GRAIN_FLUID) && defined(GRAIN_BACKREACTION)
    const bool checked_native_noscan = native_stamp_matches && gizmo_sym_num_active == 0;
#else
    const bool checked_native_noscan = native_stamp_matches;
#endif
    bool checked_native_alive = false;
    if(native_stamp_matches && !checked_native_noscan && gizmo_sym_num_active > 0 && device_csr.d_active) {
        int all_alive = 0;
        const int alive_rc = transport_subcycle_check_kept_alive_gpu(
            device_csr.d_active, gizmo_sym_num_active, all_alive);
        if(alive_rc < 0) {
            ok = 0;
            checked_native_alive = true;
        } else if(alive_rc > 0 && all_alive) {
            ok = 1;
            local_pruned = 0;
            checked_native_alive = true;
        }
    }
    if(checked_host || checked_native_noscan) {g_tsub_reuse_diag.no_scan++;}
    const bool checked_resident = checked_native_noscan || checked_native_alive
        || (ok && native_active
            && device_csr.num_active == gizmo_sym_num_active
            && transport_subcycle_check_resident_active_subseq(active.ids, active.count, device_csr.d_active,
                                                               gizmo_sym_num_active, ok, local_pruned));
    const bool needs_host_subsequence = ok && !checked_host && !checked_resident && !gizmo_controlled_stop_local_reason();
    if(needs_host_subsequence && !transport_require_host_rows(TransportHostRows::Subsequence)) {ok = 0;}
    if(needs_host_subsequence && ok) {
        /* Surviving active gas must be an exact subsequence of the kept rows. */
        step_materialize_active();
        const long n_act_list = (long)ActiveParticleList.size();
        const int *act_data = ActiveParticleList.data();
        int gpu_subseq_done = 0;
        if(n_act_list > 0 && n_act_list <= (long)INT_MAX) {
            gpu_subseq_done = transport_subcycle_check_active_subseq_gpu(
                act_data, (int)n_act_list, gizmo_sym_active_indices, gizmo_sym_num_active,
                &ok, &local_pruned);
        }
        if(!gpu_subseq_done) {
            int fast_matched = 0;
            if(n_act_list == (long)gizmo_sym_num_active && gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n_act_list)) {
                /* Fast parallel check when every active particle is still present 1-to-1 in gizmo_sym_active_indices. */
                int all_match = 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(&:all_match)
#endif
                for(long k = 0; k < n_act_list; k++) {
                    const int ii = act_data[k];
                    if(ii != gizmo_sym_active_indices[k] || P[ii].Type != 0 || P[ii].Mass <= 0) {all_match = 0;}
                }
                fast_matched = all_match;
            }
            if(!fast_matched) {
                int k = 0;
                for(long idx = 0; idx < n_act_list; idx++) {
                    const int ii = act_data[idx];
                    if(P[ii].Type != 0 || P[ii].Mass <= 0) {continue;}
                    while(k < gizmo_sym_num_active && gizmo_sym_active_indices[k] != ii) {
                        const int skipped = gizmo_sym_active_indices[k];
                        if(skipped < 0 || skipped >= NumPart || P[skipped].Type != 0 || P[skipped].Mass > 0) {ok = 0; break;}
                        local_pruned = 1;
                        k++;
                    }
                    if(!ok || k >= gizmo_sym_num_active) {ok = 0; break;}
                    k++;
                }
                while(ok && k < gizmo_sym_num_active) {
                    const int skipped = gizmo_sym_active_indices[k];
                    if(skipped < 0 || skipped >= NumPart || P[skipped].Type != 0 || P[skipped].Mass > 0) {ok = 0; break;}
                    local_pruned = 1;
                    k++;
                }
            }
        }
    }
    if(!checked_host && !checked_native_noscan) {g_tsub_reuse_diag.subseq += timediff(subseq_t0, my_second());}
    if(!ok && !rejected) {rejected |= 1u << TSUB_REJECT_ACTIVE;}
    if(gizmo_controlled_stop_local_reason()) {rejected |= 1u << TSUB_REJECT_SETUP_STOP;}
    int restored = 0;
    int parked_intact_local = 0, parked_inactive_dirty_local = 1;
    if(!rejected && g_kept_topology.parked) {
        (void)ghost_pool_parked_certificate(&parked_intact_local, &parked_inactive_dirty_local);
        const double restore_t0 = my_second();
        restored = ghost_pool_restore();
        if(!restored) {rejected |= 1u << TSUB_REJECT_RESTORE;}
        g_tsub_reuse_diag.restore += timediff(restore_t0, my_second());
    }
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    int tdt_pre_gpu_pending = 0;
    int tdt_precomputed_local = 0;
    if(!rejected && g_kept_topology.parked) {
        const int n_pre = gizmo_sym_num_active;
        const auto &dcsr = gizmo_sym_neighbor_list_device;
        const bool prefer_gpu_pre =
#ifdef COSMIC_RAY_FLUID
            !hydro_substep_use_host_omp(
                n_pre, gizmo_sym_neighbor_list.total_pairs, All.Transport_Subcycle_N);
#else
            !hydro_substep_default_space_is_host() && gizmo_particle_storage_device_reads_in_place();
#endif
        const int pre_rc = (prefer_gpu_pre && dcsr.d_active && dcsr.num_active == n_pre)
            ? transport_level_precompute_own_tdt_gpu(dcsr.d_active, n_pre) : 0;
        if(pre_rc < 0 || (pre_rc == 0 && !transport_require_host_rows(TransportHostRows::Timestep))) {
            rejected |= 1u << TSUB_REJECT_SETUP_STOP;
        } else {
            if(pre_rc == 0 && n_pre > 0) {
                gpu_finish_second_halfstep_kick();
                transport_subcycle_gpu_finish_setup();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_pre))
#endif
                for(int aa = 0; aa < n_pre; aa++) {
                    const int i = gizmo_sym_active_indices[aa];
                    if(i < 0 || i >= N_gas || P[i].Type != 0 || P[i].Mass <= 0) {continue;}
                    CellP[i].Transport_Dt_Subcycle = transport_level_own_step(i, get_particle_timestep_in_physical(i, P));
                }
            }
            tdt_pre_gpu_pending = (pre_rc > 0) ? 1 : 0;
            tdt_precomputed_local = 1;
        }
    }
#endif
    const int local_elig_changed = (eligibility != g_kept_topology.eligibility_epoch || local_pruned) ? 1 : 0;
    enum {
        rejection, eligibility_changed, has_inactive, need_full, has_halo,
        no_plan_restore, parked_clobbered, parked_inactive_dirty,
        no_delta_active_plan, no_delta_all_plan_ro, no_t1t2_plan_ro,
        no_full_ref_plan_reuse, reuse_flag_count
    };
    unsigned int flags[reuse_flag_count] = {rejected, (unsigned int)local_elig_changed};
    flags[parked_clobbered]       = (!parked_intact_local) ? 1u : 0u;
    flags[parked_inactive_dirty]  = (parked_inactive_dirty_local || local_elig_changed) ? 1u : 0u;
    flags[no_delta_active_plan]   = 1u;
    flags[no_delta_all_plan_ro]   = 1u;
    flags[no_t1t2_plan_ro]        = 1u;
    flags[no_full_ref_plan_reuse] = 1u;
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_DELTA
    static struct ghost_compact_record restore_delta = {
        transport_restore_delta_bytes(), transport_restore_delta_pack, transport_restore_delta_unpack,
        NULL, NULL,
        transport_restore_delta_pack_device, transport_restore_delta_unpack_device,
        false, false, false, transport_restore_delta_write_mask()
    };
    const bool delta_cb_ok = (restore_delta.pack_device(nullptr, nullptr, 0, restore_delta.bytes) > 0
                              && restore_delta.unpack_device(nullptr, nullptr, 0, restore_delta.bytes, nullptr, -1) > 0);
#endif
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE
    static struct ghost_compact_record restore_t1 = {
        transport_restore_tier1_bytes(), transport_restore_tier1_pack, transport_restore_tier1_unpack,
        NULL, NULL,
        transport_restore_tier1_pack_device, transport_restore_tier1_unpack_device,
        false, false, false, transport_restore_tier1_write_mask()
    };
    static struct ghost_compact_record restore_t2 = {
        transport_restore_tier2_bytes(), transport_restore_tier2_pack, transport_restore_tier2_unpack,
        NULL, NULL,
        transport_restore_tier2_pack_device, transport_restore_tier2_unpack_device,
        false, false, false, transport_restore_tier2_write_mask()
    };
    const int sends = ghost_get_send_home_count();
    flags[has_halo] = sends > 0 || ghost_get_num_ghosts() > 0;
    flags[has_inactive] = gizmo_sym_num_active < g_kept_topology.num_gas_local;
    const int n_slots_est = IMAX(NumPart, ghost_get_num_local() + ghost_get_num_ghosts());
    flags[need_full] = hydro_substep_dev_cache_needs_full_ghosts_early(
        gizmo_sym_num_active, gizmo_sym_neighbor_list.total_pairs, n_slots_est,
        ghost_get_num_ghosts(), All.Transport_Subcycle_N);
#elif defined(TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_FULL)
    static struct ghost_compact_record restore_full = {
        transport_restore_full_bytes(), transport_restore_full_pack, transport_restore_full_unpack,
        NULL, NULL,
        transport_restore_full_pack_device, transport_restore_full_unpack_device,
        false, false, false, transport_restore_full_write_mask()
    };
    const int sends = ghost_get_send_home_count();
    flags[has_halo] = sends > 0 || ghost_get_num_ghosts() > 0;
#endif
    /* Hot-path single-collective preflight: when the parked pool is locally intact and
     * inactive gas is clean (99.5%-100% of steps), preflight ONLY GHOST_CORRIDOR_ACTIVE_GAS
     * so we never grow full-halo wire slabs for an active-only restore. Rare fallback routes
     * (delta_all or legacy t1/t2/full) preflight only their exact selected range below. */
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_DELTA
    if(g_kept_topology.parked && !rejected && parked_intact_local
       && !flags[parked_inactive_dirty] && !(flags[need_full] && flags[has_halo])
       && delta_cb_ok) {
        if(ghost_corridor_plan_preflight_parked_restore(restore_delta.bytes,
                                                        /*require_inactive_range=*/0,
                                                        /*require_active_range=*/1,
                                                        /*require_all_range=*/0) != 0) {
            flags[no_delta_active_plan] = 0u;
        }
    }
    if(g_kept_topology.parked && !rejected && parked_intact_local
       && !(flags[need_full] && flags[has_halo]) && delta_cb_ok) {
        const int ok_all = flags[parked_inactive_dirty]
            ? ghost_corridor_plan_preflight_parked_restore(restore_delta.bytes,
                                                           /*require_inactive_range=*/0,
                                                           /*require_active_range=*/0,
                                                           /*require_all_range=*/1)
            : ghost_corridor_plan_can_restore_now(restore_delta.bytes,
                                                  /*require_inactive_range=*/0,
                                                  /*require_active_range=*/0,
                                                  /*require_all_range=*/1);
        if(ok_all != 0) {
            flags[no_delta_all_plan_ro] = 0u;
        }
    }
    if(g_kept_topology.parked && !rejected && !(flags[need_full] && flags[has_halo])) {
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE
        const size_t plan_req_b = (restore_t1.bytes > restore_t2.bytes) ? restore_t1.bytes : restore_t2.bytes;
        const bool cb_ok = (restore_t1.pack_device(nullptr, nullptr, 0, restore_t1.bytes) > 0
                            && restore_t1.unpack_device(nullptr, nullptr, 0, restore_t1.bytes, nullptr, -1) > 0
                            && restore_t2.pack_device(nullptr, nullptr, 0, restore_t2.bytes) > 0
                            && restore_t2.unpack_device(nullptr, nullptr, 0, restore_t2.bytes, nullptr, -1) > 0);
        if(cb_ok && ghost_corridor_plan_can_restore_now(plan_req_b, /*require_inactive_range=*/1,
                                                        /*require_active_range=*/0,
                                                        /*require_all_range=*/1) != 0) {
            flags[no_t1t2_plan_ro] = 0u;
        }
#elif defined(TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_FULL)
        const bool cb_ok = (restore_full.pack_device(nullptr, nullptr, 0, restore_full.bytes) > 0
                            && restore_full.unpack_device(nullptr, nullptr, 0, restore_full.bytes, nullptr, -1) > 0);
        if(cb_ok && ghost_corridor_plan_can_restore_now(restore_full.bytes, /*require_inactive_range=*/0,
                                                        /*require_active_range=*/0,
                                                        /*require_all_range=*/1) != 0) {
            flags[no_t1t2_plan_ro] = 0u;
        }
#endif
    }
    flags[no_plan_restore] = 1u;
#else
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE
    if(g_kept_topology.parked && !rejected) {
        const size_t plan_req_b = (restore_t1.bytes > restore_t2.bytes) ? restore_t1.bytes : restore_t2.bytes;
        const bool cb_ok = (restore_t1.pack_device(nullptr, nullptr, 0, restore_t1.bytes) > 0
                            && restore_t1.unpack_device(nullptr, nullptr, 0, restore_t1.bytes, nullptr, -1) > 0
                            && restore_t2.pack_device(nullptr, nullptr, 0, restore_t2.bytes) > 0
                            && restore_t2.unpack_device(nullptr, nullptr, 0, restore_t2.bytes, nullptr, -1) > 0);
        const bool preflight_ok = cb_ok
            && (ghost_corridor_plan_preflight_parked_restore(plan_req_b, /*require_inactive_range=*/1) != 0);
        if(!preflight_ok) {flags[no_plan_restore] = 1u;}
    } else {
        flags[no_plan_restore] = 1u;
    }
#elif defined(TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_FULL)
    if(g_kept_topology.parked && !rejected) {
        const bool cb_ok = (restore_full.pack_device(nullptr, nullptr, 0, restore_full.bytes) > 0
                            && restore_full.unpack_device(nullptr, nullptr, 0, restore_full.bytes, nullptr, -1) > 0);
        const bool preflight_ok = cb_ok
            && (ghost_corridor_plan_preflight_parked_restore(restore_full.bytes, /*require_inactive_range=*/0) != 0);
        if(!preflight_ok) {flags[no_plan_restore] = 1u;}
    } else {
        flags[no_plan_restore] = 1u;
    }
#else
    flags[no_plan_restore] = 1u;
#endif
#endif
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE
    /* Evaluated on EVERY parked rank regardless of local need_full/has_halo so the
     * global MPI_BOR decision to preserve g_parked_corridor_plan across in-place
     * ghost_refresh_values() is strictly symmetric across MPI_COMM_WORLD. */
    if(g_kept_topology.parked && !rejected) {
        size_t full_ref_plan_b = 64;
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
        const size_t grad_b = transport_gradient_ghost_record_bytes_ssot();
        if(grad_b > full_ref_plan_b) {full_ref_plan_b = grad_b;}
#endif
        if(ghost_corridor_plan_can_restore_now(full_ref_plan_b, /*require_inactive_range=*/1,
                                               /*require_active_range=*/1,
                                               /*require_all_range=*/1) != 0) {
            flags[no_full_ref_plan_reuse] = 0u;
        }
    }
#endif
    if(NTask > 1) {
        const double allred_t0 = my_second();
        MPI_Allreduce(MPI_IN_PLACE, flags, reuse_flag_count, MPI_UNSIGNED, MPI_BOR, MPI_COMM_WORLD);
        g_tsub_reuse_diag.allred += timediff(allred_t0, my_second());
    }
    for(int why = 0; why < TSUB_REJECT_N; why++) {
        if(flags[rejection] & (1u << why)) {g_tsub_reuse_diag.rejected[why]++;}
    }
    if((flags[rejection] & (1u << TSUB_REJECT_SETUP_STOP)) && !gizmo_controlled_stop_local_reason()) {
        gizmo_request_controlled_stop(7724, "Transport topology validation failed on a peer", __FILE__, __LINE__, __FUNCTION__);
    }
    int all_ok = (flags[rejection] == 0);
    const int any_elig_changed = flags[eligibility_changed];
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_DELTA
    const bool allow_delta = all_ok && g_kept_topology.parked
        && !flags[parked_clobbered]
        && !(flags[need_full] && flags[has_halo]);
    const bool use_delta_active = allow_delta && !flags[parked_inactive_dirty];
    const bool use_delta_all    = allow_delta && flags[parked_inactive_dirty];
    bool use_direct_plan_restore = false;
    if(use_delta_active) {
        use_direct_plan_restore = !flags[no_delta_active_plan];
    } else if(use_delta_all) {
        if(!flags[no_delta_all_plan_ro]) {
            use_direct_plan_restore = true;
        } else {
            unsigned int fb_fail = (delta_cb_ok
                && ghost_corridor_plan_preflight_parked_restore(restore_delta.bytes,
                                                                /*require_inactive_range=*/0,
                                                                /*require_active_range=*/0,
                                                                /*require_all_range=*/1) != 0) ? 0u : 1u;
            if(NTask > 1) {
                const double allred_t0 = my_second();
                MPI_Allreduce(MPI_IN_PLACE, &fb_fail, 1, MPI_UNSIGNED, MPI_BOR, MPI_COMM_WORLD);
                g_tsub_reuse_diag.allred += timediff(allred_t0, my_second());
            }
            use_direct_plan_restore = (fb_fail == 0u);
        }
    } else if(all_ok && g_kept_topology.parked && !(flags[need_full] && flags[has_halo])) {
        if(!flags[no_t1t2_plan_ro]) {
            use_direct_plan_restore = true;
        } else {
            unsigned int fb_fail = 1u;
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE
            const size_t plan_req_b = (restore_t1.bytes > restore_t2.bytes) ? restore_t1.bytes : restore_t2.bytes;
            const bool cb_ok = (restore_t1.pack_device(nullptr, nullptr, 0, restore_t1.bytes) > 0
                                && restore_t1.unpack_device(nullptr, nullptr, 0, restore_t1.bytes, nullptr, -1) > 0
                                && restore_t2.pack_device(nullptr, nullptr, 0, restore_t2.bytes) > 0
                                && restore_t2.unpack_device(nullptr, nullptr, 0, restore_t2.bytes, nullptr, -1) > 0);
            if(cb_ok && ghost_corridor_plan_preflight_parked_restore(plan_req_b, /*require_inactive_range=*/1,
                                                                     /*require_active_range=*/0,
                                                                     /*require_all_range=*/1) != 0) {
                fb_fail = 0u;
            }
#elif defined(TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_FULL)
            const bool cb_ok = (restore_full.pack_device(nullptr, nullptr, 0, restore_full.bytes) > 0
                                && restore_full.unpack_device(nullptr, nullptr, 0, restore_full.bytes, nullptr, -1) > 0);
            if(cb_ok && ghost_corridor_plan_preflight_parked_restore(restore_full.bytes, /*require_inactive_range=*/0,
                                                                     /*require_active_range=*/0,
                                                                     /*require_all_range=*/1) != 0) {
                fb_fail = 0u;
            }
#endif
            if(NTask > 1) {
                const double allred_t0 = my_second();
                MPI_Allreduce(MPI_IN_PLACE, &fb_fail, 1, MPI_UNSIGNED, MPI_BOR, MPI_COMM_WORLD);
                g_tsub_reuse_diag.allred += timediff(allred_t0, my_second());
            }
            use_direct_plan_restore = (fb_fail == 0u);
        }
    }
#else
    const bool use_direct_plan_restore = (all_ok && g_kept_topology.parked
                                          && !flags[no_plan_restore]
                                          && !(flags[need_full] && flags[has_halo]));
#endif
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE
    const bool defer_parked_for_full_ref = all_ok && g_kept_topology.parked
        && (flags[need_full] && flags[has_halo]) && !flags[no_full_ref_plan_reuse];
#else
    const bool defer_parked_for_full_ref = false;
#endif
    if(!defer_parked_for_full_ref) {
        ghost_corridor_plan_restore_parked(use_direct_plan_restore);
    }
    const bool restore_needs_host_drain = !all_ok || !use_direct_plan_restore
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE
        || (flags[need_full] && flags[has_halo])
#elif !defined(TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_FULL)
        || true
#endif
        ;
    if(restore_needs_host_drain) {
        gpu_finish_second_halfstep_kick();
    }
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    if(tdt_pre_gpu_pending && restore_needs_host_drain) {
        transport_subcycle_gpu_finish_setup();
    }
#endif
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_DELTA
    if(use_delta_active || use_delta_all) {
        const double t1_plan_t0 = my_second();
        int delta_ok = 0;
        if(use_direct_plan_restore) {
            struct ghost_compact_record d_rec = restore_delta;
            d_rec.device_direct = true;
            delta_ok = ghost_corridor_plan_run_restore(
                &d_rec, use_delta_active ? GHOST_CORRIDOR_ACTIVE_GAS : GHOST_CORRIDOR_ALL_GHOSTS,
                /*pool_intact=*/1);
        } else if(use_delta_active) {
            delta_ok = (ghost_refresh_values_compact_filtered_restore(&restore_delta, transport_restore_active_filter, NULL) == GHOST_REFRESH_OK) ? 1 : 0;
        } else {
            delta_ok = (ghost_refresh_values_compact_restore(&restore_delta) == GHOST_REFRESH_OK) ? 1 : 0;
        }
        g_tsub_reuse_diag.t1 += timediff(t1_plan_t0, my_second());
        if(!delta_ok) {
            all_ok = 0;
        } else {
            if(use_delta_active) {g_tsub_reuse_diag.delta_act++;} else {g_tsub_reuse_diag.delta_all++;}
            /* Parked ghost pool is intact (inactive gradients untouched; restore_delta carries
             * all post-park scalar/CR/RT updates, and sub-0 gradient refresh writes active rows only). */
            g_tsub_inactive_grads_certified = true;
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE
            if(flags[has_halo]) {g_substep_ghosts_compact_only = 1;}
#elif defined(TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_FULL)
            g_substep_ghosts_compact_only = 0;
#endif
        }
    } else
#endif
#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE
    if(all_ok && g_kept_topology.parked) {
        if(flags[need_full] && flags[has_halo]) {
            const double full_ref_t0 = my_second();
            const int refresh_rc = ghost_refresh_values();
            if(refresh_rc != GHOST_REFRESH_OK) {all_ok = 0;}
            else {g_tsub_inactive_grads_certified = true;}
            if(defer_parked_for_full_ref) {
                ghost_corridor_plan_restore_parked(refresh_rc == GHOST_REFRESH_OK);
            }
            g_tsub_reuse_diag.full_ref += timediff(full_ref_t0, my_second());
        } else {
            const double t1_plan_t0 = my_second();
            int t1_ok = 0;
            if(use_direct_plan_restore) {
                struct ghost_compact_record t1_rec = restore_t1;
                t1_rec.device_direct = true;
                t1_ok = ghost_corridor_plan_run_restore(&t1_rec, GHOST_CORRIDOR_ALL_GHOSTS);
            } else {
                t1_ok = (ghost_refresh_values_compact_restore(&restore_t1) == GHOST_REFRESH_OK) ? 1 : 0;
            }
            g_tsub_reuse_diag.t1 += timediff(t1_plan_t0, my_second());
            if(!t1_ok) {
                all_ok = 0;
            } else {
                if(flags[has_inactive] && flags[has_halo]) {
                    size_t plan_max = (restore_t2.bytes > 64) ? restore_t2.bytes : 64;
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
                    const size_t grad_b = transport_gradient_ghost_record_bytes_ssot();
                    if(grad_b > plan_max) {plan_max = grad_b;}
#endif
                    const double t2_plan_t0 = my_second();
                    const int t2_plan_ok = ghost_corridor_plan_build(plan_max);
                    g_tsub_reuse_diag.t2_plan += timediff(t2_plan_t0, my_second());
                    struct ghost_compact_record t2_rec = restore_t2;
                    t2_rec.device_direct = use_direct_plan_restore;
                    const double t2_run_t0 = my_second();
                    if(t2_plan_ok && ghost_corridor_plan_run(&t2_rec, GHOST_CORRIDOR_INACTIVE_GAS)) {
                        g_tsub_reuse_diag.t2_run += timediff(t2_run_t0, my_second());
                        /* pure P2P inactive-gas restore succeeded */
                    } else {
                        gpu_finish_second_halfstep_kick();
                        transport_subcycle_gpu_finish_setup();
                        if(ghost_refresh_values_compact_filtered(&restore_t2, transport_restore_inactive_filter, NULL) != GHOST_REFRESH_OK) {
                            g_tsub_reuse_diag.t2_run += timediff(t2_run_t0, my_second());
                            all_ok = 0;
                        } else {g_tsub_reuse_diag.t2_run += timediff(t2_run_t0, my_second());}
                    }
                }
                // Restore still stamps an empty pool current. There are no partial records to upgrade.
                if(all_ok && flags[has_halo]) {g_substep_ghosts_compact_only = 1;}
            }
        }
    }
#elif defined(TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_FULL)
    if(all_ok && g_kept_topology.parked) {
        const double t1_full_t0 = my_second();
        int t1_full_ok = 0;
        if(use_direct_plan_restore) {
            struct ghost_compact_record full_rec = restore_full;
            full_rec.device_direct = true;
            t1_full_ok = ghost_corridor_plan_run_restore(&full_rec, GHOST_CORRIDOR_ALL_GHOSTS);
        } else {
            t1_full_ok = (ghost_refresh_values_compact_restore(&restore_full) == GHOST_REFRESH_OK) ? 1 : 0;
        }
        g_tsub_reuse_diag.t1 += timediff(t1_full_t0, my_second());
        if(!t1_full_ok) {all_ok = 0;}
        else {g_tsub_inactive_grads_certified = true;}
        /* Certified full-consumer restore for audited MFM CR/MG/gradient-refresh builds:
         * all ghost fields consumed by FIRST, LATER, and gradient refresh are populated. */
        g_substep_ghosts_compact_only = 0;
    }
#else
    if(all_ok && g_kept_topology.parked
       && ghost_refresh_values() != GHOST_REFRESH_OK) {all_ok = 0;}
    else if(all_ok) {g_tsub_inactive_grads_certified = true;}
#endif
    if(!all_ok) {
        transport_subcycle_gpu_finish_setup();
        if(flags[rejection] == 0) {g_tsub_reuse_diag.refresh_failed++;}
        g_substep_ghosts_compact_only = 0;
        if(restored) {ghost_exchange_cleanup();} else {ghost_pool_discard_parked();}
        transport_release_symmetric_list();
        return 0;
    }
    if(any_elig_changed) {
        /* Only ranks that lost a local gas cell or hold a ghost slot whose refreshed owner became
         * non-gas / Mass<=0 can have dead entries in gizmo_sym_*; unaffected ranks skip the full
         * pair compaction scan in O(N_ghost) instead of O(total_pairs). */
        const double prune_t0 = my_second();
        int need_local_prune = local_elig_changed;
        if(!need_local_prune && ghost_pool_is_live()) {
            const int g0 = ghost_get_num_local();
            const int ng_elig = ghost_get_num_ghosts();
            if(ng_elig > gizmo_sym_neighbor_list.total_pairs && gizmo_sym_neighbor_list.total_pairs > 0) {
                // On tiny steps the CSR touches fewer particles than the ghost-slot scan.
                need_local_prune = 1;
            } else if(gizmo_sym_neighbor_list.total_pairs > 0
                      && !transport_subcycle_check_ghosts_eligible_gpu(g0, ng_elig, &need_local_prune)) {
                transport_subcycle_gpu_finish_setup();
                const int g1 = g0 + ng_elig;
                for(int j = g0; j < g1; j++) {
                    if(P[j].Type != 0 || P[j].Mass <= 0) {need_local_prune = 1; break;}
                }
            }
        }
        int new_n_act = gizmo_sym_num_active;
        bool prune_ok = true;
        if(need_local_prune) {
            const int old_n_act = gizmo_sym_num_active;
            const int64_t old_pairs = gizmo_sym_neighbor_list.total_pairs;
            int64_t new_pairs = 0;
            int64_t *offsets = gizmo_sym_csr_offsets();
            int *neighbors = gizmo_sym_neighbor_list.neighbors;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
            if(tdt_pre_gpu_pending) {transport_subcycle_gpu_finish_setup();}
#endif
            int pruned_gpu_or_fast = transport_subcycle_prune_csr_gpu(
                NumPart, old_n_act, old_pairs, gizmo_sym_active_indices, offsets, neighbors,
                &gizmo_sym_neighbor_list_device, &new_n_act, &new_pairs);
            if(!pruned_gpu_or_fast) {
                prune_ok = !gizmo_controlled_stop_local_reason()
                    && transport_require_host_rows(TransportHostRows::Prune) && gizmo_sym_ensure_host_csr();
            }
            if(!pruned_gpu_or_fast && prune_ok) {
                transport_subcycle_gpu_finish_setup();
                offsets = gizmo_sym_csr_offsets();
                neighbors = gizmo_sym_neighbor_list.neighbors;
                gizmo_sym_neighbor_list_device.num_active = -1;  /* host pairs become authoritative */
                new_n_act = 0;
                new_pairs = 0;
                if(old_n_act > 0 && offsets && (old_pairs == 0 || neighbors)) {
                    for(int aa = 0; aa < old_n_act; aa++) {
                        const int i = gizmo_sym_active_indices[aa];
                        const int64_t q0 = offsets[aa], q1 = offsets[aa + 1];
                        if(i < 0 || i >= NumPart || P[i].Type != 0 || P[i].Mass <= 0) {continue;}
                        gizmo_sym_active_indices[new_n_act] = i;
                        offsets[new_n_act] = new_pairs;
                        for(int64_t q = q0; q < q1; q++) {
                            const int j = neighbors[q];
                            if(j >= 0 && j < NumPart && P[j].Type == 0 && P[j].Mass > 0) {
                                neighbors[new_pairs++] = j;
                            }
                        }
                        new_n_act++;
                    }
                    offsets[new_n_act] = new_pairs;
                }
            }
            if(!prune_ok) {new_n_act = old_n_act; new_pairs = old_pairs;}
            /* Keep memory_ledger kept-list accounting exact against free_neighbor_list / gizmo_sym_neighbor_list_free */
            if(gizmo_sym_neighbor_list.on_heap) {
                const long long old_csr_bytes = (gizmo_sym_neighbor_list.offsets ? (long long)(old_n_act + 1) * sizeof(int64_t) : 0)
                    + (long long)(old_pairs > 0 ? old_pairs : 1) * sizeof(int);
                const long long new_csr_bytes = (gizmo_sym_neighbor_list.offsets ? (long long)(new_n_act + 1) * sizeof(int64_t) : 0)
                    + (long long)(new_pairs > 0 ? new_pairs : 1) * sizeof(int);
                if(new_csr_bytes != old_csr_bytes) {gizmo_kept_list_grow(new_csr_bytes - old_csr_bytes);}
            }
            gizmo_sym_num_active = new_n_act;
            gizmo_sym_neighbor_list.num_active = new_n_act;
            gizmo_sym_neighbor_list.total_pairs = new_pairs;
            if(prune_ok && g_transport_rows.reserved) {
                g_transport_rows.device_rows = gizmo_sym_neighbor_list_device.d_active;
                g_transport_rows.count = new_n_act;
                ++g_transport_rows.order;
            }
        }
        const int prune_any_local = (new_n_act > 0) ? 1 : 0;
        const int prune_fail_local = (!prune_ok || gizmo_controlled_stop_local_reason() != nullptr) ? 1 : 0;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
        /* Defer the prune vote into transport_level_assign()'s need_in Allreduce only when
         * tdt_precomputed_local is true (rank-uniform via flags vote), which guarantees
         * tdt_exch is skipped; ghost_corridor_plan_build() may still run if invalid and
         * drains stops collectively. */
        if(NTask > 1 && g_kept_topology.parked && tdt_precomputed_local) {
            g_tsub_prune_vote_deferred = 1;
            g_tsub_prune_any_active_local = prune_any_local;
            g_tsub_prune_failed_local = prune_fail_local;
            g_tsub_reuse_diag.prune += timediff(prune_t0, my_second());
            g_tsub_tdt_precomputed_in_restore = 1;
            return 1;
        }
#endif
        const int prune_flags[2] = {prune_any_local, prune_fail_local};
        int all_prune_flags[2] = {};
        const double allred_active_t0 = my_second();
        if(NTask > 1) {
            MPI_Allreduce(prune_flags, all_prune_flags, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        } else {
            std::copy_n(prune_flags, 2, all_prune_flags);
        }
        gizmo_sym_any_active_global = all_prune_flags[0];
        if(all_prune_flags[1]) {
            g_tsub_reuse_diag.prune_failed++;
            g_substep_ghosts_compact_only = 0;
            ghost_exchange_cleanup();
            transport_release_symmetric_list();
            gizmo_request_controlled_stop(7724, "Transport CSR eligibility pruning failed", __FILE__, __LINE__, __FUNCTION__);
            return 0;
        }
        g_tsub_reuse_diag.allred += timediff(allred_active_t0, my_second());
        g_tsub_reuse_diag.prune += timediff(prune_t0, my_second());
    }
    g_tsub_reuse_diag.ok++;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    /* Collective agreement: every rank passed the flags vote (including TDT precompute status)
     * and restore/prune checks, so tdt_precomputed_local is uniform across all ranks here. */
    if(g_kept_topology.parked && tdt_precomputed_local) {
        g_tsub_tdt_precomputed_in_restore = 1;
    }
#endif
    return 1;
}

/* The topology the sub-step loop consumes (active-index list + gas ghost pool + shared
 * symmetric gas list, gizmo_sym_*): the hydro pass's, when it was kept and is still valid,
 * else built here, after every particle-set mutation of the window above. Freed after the
 * loop (run.cc: gizmo_sym_neighbor_list_free + ghost_exchange_cleanup). */
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
static void transport_level_assign(void);   /* per-cell sub-step levels: below */
#endif
static int g_tsub_setup_stop_polled = 0;    /* strictly rank-uniform flag set inside transport_level_assign() */
void transport_subcycle_prepare_topology(void)
{
    transport_substep_kick_init_causal_trace();
    g_tsub_diag_topo_calls++;
    const double topo_start = my_second();
    cpu_charge(CPU_MISC, measure_time());
    tsub_hbm_mirror_invalidate();
    g_substep_ghosts_compact_only = 0;
    g_tsub_inactive_grads_certified = false;
    g_substep_cache_acquired_for_step = 0;
    g_tsub_setup_stop_polled = 0;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    g_tsub_tdt_precomputed_in_restore = 0;
    g_tsub_prune_vote_deferred = 0;
    g_tsub_prune_any_active_local = 0;
    g_tsub_prune_failed_local = 0;
#endif
    g_transport_pair_starts.clear();
    if(!transport_subcycle_reuse_kept_topology())
    {
        /* Rank-uniform miss branch: drain any prior local stop collectively before
         * entering gizmo_gradients_prep_symlist() so no rank returns early alone. */
        gizmo_exit_bad_stop_if_requested("transport_subcycle:prepare_topology");
        const double gsl_safety = gizmo_ghost_safety_factor();
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
        const double fresh_t0 = my_second();
        int *fresh_deferred = nullptr;
        gizmo_gradients_prep_symlist(gsl_safety, gsl_safety, false, 0,
                                     &gizmo_sym_neighbor_list_device, 0, nullptr,
                                     &fresh_deferred, /*defer_forward_stop_poll=*/true);
        if(fresh_deferred != nullptr) {
            static uint64_t g_fresh_row_order = (1ULL << 62);
            g_transport_rows = {fresh_deferred, (size_t)gizmo_sym_num_active * sizeof(int),
                                gizmo_sym_neighbor_list_device.d_active, gizmo_sym_num_active,
                                ++g_fresh_row_order, false, false, false};
        }
        g_tsub_reuse_diag.fresh += timediff(fresh_t0, my_second());
        /* Rank-uniform collective drain of defer_forward_stop_poll before transport_level_assign():
         * when any rank has active gas, ghost_corridor_plan_build() drains the deferred stop
         * collectively AND builds the corridor plan needed by tdt_exch and round-0 gradients. */
        int fresh_stop = 0;
        if(NTask > 1) {
            if(gizmo_sym_any_active_global) {
                size_t plan_b = sizeof(CellP[0].Transport_Dt_Subcycle);
                if(sizeof(int) > plan_b) {plan_b = sizeof(int);}
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
                const size_t grad_b = transport_gradient_ghost_record_bytes_ssot();
                if(grad_b > plan_b) {plan_b = grad_b;}
#endif
                (void)ghost_corridor_plan_build(plan_b);
                fresh_stop = (gizmo_controlled_stop_local_reason() != NULL) ? 1 : 0;
            } else {
                StepControlReduction sr{};
                gizmo_reduce_step_control(sr);
                fresh_stop = sr.stop;
            }
        } else {
            fresh_stop = (gizmo_controlled_stop_local_reason() != NULL) ? 1 : 0;
        }
        if(fresh_stop) {return;}
#else
        const double fresh_t0 = my_second();
        gizmo_gradients_prep_symlist(gsl_safety, gsl_safety, false, 0, NULL);
        g_tsub_reuse_diag.fresh += timediff(fresh_t0, my_second());
#endif
        g_tsub_inactive_grads_certified = (gizmo_controlled_stop_local_reason() == NULL);
    }
    g_tsub_topo_diag.symlist += timediff(topo_start, my_second());
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    /* P0-1: when prune_vote is deferred, enter transport_level_assign() unconditionally so a
     * rank holding a pending local stop or prune failure still participates in need_in. */
    if(gizmo_controlled_stop_local_reason() == NULL || g_tsub_prune_vote_deferred) {transport_level_assign();}
#else
    (void)transport_require_host_rows(TransportHostRows::LevelHost);
#endif
    transport_subcycle_gpu_finish_setup();
    cpu_charge(CPU_TRANSPORT_TOPO, measure_time());
}

void transport_subcycle_finish_topology(void)
{
    const double finish_start = my_second();
    transport_substep_async_drain("transport_subcycle_finish_topology");
    /* Stage 157 Pillar C1 (OTH-07): Async wakeup writeback owns all its MPI/pinned buffers by
     * value and writes only local CellP[].Wakeup/WakeupDirty (unread by cooling & RT injection).
     * Deferring ghost_writeback_finish_wakeup_prezeroed_gpu_async() past cooling_parent_routine()
     * overlaps the ~3.5 s collective wakeup tail behind local cooling; fail-closed drains run
     * before grain_promotion/SF, at the end of calculate_non_standard_physics(), and at the top
     * of rearrange_particle_sequence(), domain_Decomposition(), and transport_substep_rebuild_topology(). */
#ifdef TRANSPORT_SUBSTEP_KICK_INPLACE_GPU
    transport_substep_kick_inplace_gpu_invalidate();
#endif
    tsub_hbm_mirror_invalidate();
    g_tsub_inactive_grads_certified = false;
    g_transport_pair_starts.clear();
    hydro_substep_dev_cache_clear_uploaded_csr();
    transport_release_symmetric_list();
    ghost_exchange_cleanup();
    g_tsub_topo_diag.finish += timediff(finish_start, my_second());
    transport_subcycle_topo_diag_print();
#if defined(OTH_P0_SCOREBOARD) && defined(TSUB_CR_GPU_PIPELINE_ELIGIBLE) && defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS)
    if(ThisTask == 0 && g_tsub_diag_topo_calls % 100 == 0) {transport_gradient_cr_small_route_report();}
#endif
    if(ThisTask == 0 && g_tsub_diag_topo_calls % 100 == 0) {
        printf("..tsub_host_rows (rank0, cum): device_keeps=%llu empty_keeps=%llu subsequence=%llu "
               "timestep=%llu prune=%llu refresh=%llu level_host=%llu level_schedule=%llu "
               "lazy_pack=%llu lazy_mirror=%llu lazy_fb=%llu bytes=%llu\n",
               (unsigned long long)g_transport_device_keeps, (unsigned long long)g_transport_empty_keeps,
               (unsigned long long)g_transport_host_reads[(int)TransportHostRows::Subsequence],
               (unsigned long long)g_transport_host_reads[(int)TransportHostRows::Timestep],
               (unsigned long long)g_transport_host_reads[(int)TransportHostRows::Prune],
               (unsigned long long)g_transport_host_reads[(int)TransportHostRows::Refresh],
               (unsigned long long)g_transport_host_reads[(int)TransportHostRows::LevelHost],
               (unsigned long long)g_transport_host_reads[(int)TransportHostRows::LevelSchedule],
               (unsigned long long)g_transport_host_reads[(int)TransportHostRows::LazyPackFirst],
               (unsigned long long)g_transport_host_reads[(int)TransportHostRows::LazyMirrorDirty],
               (unsigned long long)g_transport_host_reads[(int)TransportHostRows::LazyFallback],
               (unsigned long long)g_transport_host_bytes);
    }
    ghost_refresh_stride_plan_print_diag(g_tsub_diag_topo_calls, g_tsub_diag_topo_smooth_rounds);
    ghost_refresh_stride_plan_report_balance_window();
    transport_substep_kick_report_causal_window(g_tsub_diag_topo_calls);
}

/* ======================================================================================== */
/* GPU dispatcher (transport_subcycle_exchange_fluxes below) consumes hydro_data_out
   directly. The legacy CPU-tree scaffolding (particle2in_transport,
   out2particle_transport, transport_flux_evaluate, and the old code_block_xchange
   headers) is retired. */


/* ===== INITIAL OPERATIONS (zero rate arrays) ===== */
/* n_rows: the cells updating at this sub-step are the first n_rows rows of the shared list (with per-cell levels;
   otherwise every active gas cell) */
void transport_flux_initial_operations(int n_rows)
{
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    if(n_rows > 0 && !transport_require_host_rows(TransportHostRows::LevelHost)) {
        g_transport_substep_flush_failed = 1;
        return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows))
#endif
    for(int aa = 0; aa < n_rows; aa++) {
        int i = gizmo_sym_active_indices[aa];
#else
    (void)n_rows;
    step_materialize_active();
    const int n_act = (int)ActiveParticleList.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_act))
#endif
    for(int aa = 0; aa < n_act; aa++) {
        int i = ActiveParticleList[aa];
#endif
        int k;
        if(P[i].Type != 0 || P[i].Mass <= 0) continue;
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_ENERGY)
        for(k=0; k<N_RT_FREQ_BINS; k++) CellP[i].Dt_Rad_E_gamma[k] = 0;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        for(k=0; k<N_RT_FREQ_BINS; k++) CellP[i].Dt_Rad_Flux[k] = {};
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
        CellP[i].Dt_Rad_E_gamma_T_weighted_IR = 0;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_INTENSITIES)
        for(k=0; k<N_RT_FREQ_BINS; k++) {for(int k_dir=0; k_dir<N_RT_INTENSITY_BINS; k_dir++) {CellP[i].Dt_Rad_Intensity[k][k_dir] = 0;}}
#endif
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) for(int km=0;km<9;km++) CellP[i].CBE_Rad_moments_dt[kf][kb][km]=0;
#ifdef RT_INFRARED
        for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) CellP[i].CBE_Rad_IR_S_dt[kb]=0;
#endif
#endif
#ifdef COSMIC_RAY_FLUID
        for(k=0; k<N_CR_PARTICLE_BINS; k++) {
            CellP[i].DtCosmicRayEnergy[k] = 0;
#if defined(CRFLUID_EVOLVE_SPECTRUM)
            CellP[i].DtCosmicRay_Number_in_Bin[k] = 0;
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
            for(int kAlf=0; kAlf<2; kAlf++) {CellP[i].DtCosmicRayAlfvenEnergy[k][kAlf] = 0;}
#endif
        }
#endif
    }
}


/* g_transport_substep_flush_failed declared near top of file */

/* The gas-cell fields a sub-step's kick (and, under TRANSPORT_SUBCYCLE_COOLING,
   the in-substep cooling/EOS/chemistry update) changes that a neighbour's pair
   evaluation or gradient refresh reads are defined SSOT in hydro_pair_types.h
   (transport_substep_ghost_fields / transport_gradient_ghost_fields) so host
   packing and device HBM packing/unpacking stay bit-identical. */
static size_t transport_substep_ghost_record_bytes(void)
{
    return transport_substep_ghost_record_bytes_ssot();
}
static void transport_substep_ghost_pack(int index, char *dst)
{
    const size_t rb = transport_substep_ghost_record_bytes();
    if(P[index].Type != 0 || index >= N_gas) {memset(dst, 0, rb); return;}
    if(transport_substep_kick_hbm_try_pack_ghost(index, dst, rb)) {return;}
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    transport_substep_direct_ghost_pack_wire(dst, CellP[index].Rad_E_gamma_Pred,
                                             CellP[index].Rad_Kappa[RT_FREQ_BIN_INFRARED],
                                             CellP[index].Radiation_Temperature,
                                             CellP[index].Rad_Flux_Pred);
#else
    transport_field_byte_packer packer{dst};
    transport_substep_ghost_fields(P[index], CellP[index], packer);
#endif
}
static void transport_substep_ghost_unpack(int index, const char *src)
{
    if(g_transport_substep_flush_failed || P[index].Type != 0) {return;}
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    transport_substep_direct_ghost_unpack_wire(src, CellP[index].Rad_E_gamma_Pred,
                                               &CellP[index].Rad_Kappa[RT_FREQ_BIN_INFRARED],
                                               &CellP[index].Radiation_Temperature,
                                               CellP[index].Rad_Flux_Pred);
#else
    transport_field_byte_unpacker unpacker{src};
    transport_substep_ghost_fields(P[index], CellP[index], unpacker);
#endif
}
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
static int transport_substep_ghost_unpack_batch(const int *slots, const char *buf, int n, size_t rb)
{
    if(g_transport_substep_flush_failed) {return 1;}
    if(n < 0) {
        if(!hydro_substep_dev_cache_flush_ghosts_to_host(CellP, ghost_get_num_local(), ghost_get_num_ghosts())) {
            /* Flush failed (controlled stop requested, cell cache released): latch failure and skip host unpack on this rank. */
            g_transport_substep_flush_failed = 1;
            return 1;
        }
        return 0;
    }
    if(hydro_substep_dev_cache_unpack_ghosts_direct(slots, buf, n, rb)) {return 1;}
    /* Direct unpack declined: flush any device-resident ghost state back to CellP before host unpack runs. */
    if(!hydro_substep_dev_cache_flush_ghosts_to_host(CellP, ghost_get_num_local(), ghost_get_num_ghosts())) {
        /* Flush failed (controlled stop requested, cell cache released): latch failure and skip host unpack on this rank. */
        g_transport_substep_flush_failed = 1;
        return 1;
    }
    return 0;
}
static int transport_substep_ghost_pack_device(const int *d_slots, char *d_buf, int n, size_t rb)
{
    if(g_transport_substep_flush_failed) {return 0;}
    return hydro_substep_dev_cache_pack_ghosts_device(d_slots, d_buf, n, rb);
}
static int transport_substep_ghost_unpack_device(const int *d_slots, const char *d_buf, int n,
                                                 size_t rb, const int *h_slots, int class_id)
{
    if(n == -2) {
        transport_substep_async_drain("tsub_ghost_unpack_host_fb");
        if(g_transport_substep_flush_failed) {return 1;}
        return hydro_substep_dev_cache_unpack_ghosts_device(d_slots, d_buf, n, rb, h_slots, class_id);
    }
    if(g_transport_substep_flush_failed) {return (n == 0) ? 0 : 1;}
    return hydro_substep_dev_cache_unpack_ghosts_device(d_slots, d_buf, n, rb, h_slots, class_id);
}
#else
static int transport_substep_generic_pack_device_guarded(const int *d_slots, char *d_buf, int n, size_t rb)
{
    if(g_substep_run_on_host) {return 0;}
    if(g_transport_substep_flush_failed || hydro_substep_dev_cache_is_cells_active()
       || transport_substep_kick_hbm_is_active()) {return 0;}
    return transport_substep_generic_ghost_pack_device(d_slots, d_buf, n, rb);
}
static int transport_substep_generic_unpack_device_guarded(const int *d_slots, const char *d_buf, int n,
                                                           size_t rb, const int *h_slots, int class_id)
{
    if(n == -2) {transport_substep_async_drain("tsub_generic_unpack_host_fb"); return 1;}
    if(g_substep_run_on_host) {return 0;}
    if(g_transport_substep_flush_failed) {return (n == 0) ? 0 : 1;}
    if(hydro_substep_dev_cache_is_cells_active() || transport_substep_kick_hbm_is_active()) {return 0;}
    return transport_substep_generic_ghost_unpack_device(d_slots, d_buf, n, rb, h_slots, class_id);
}
#endif

#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
static size_t transport_gradient_ghost_record_bytes(void)
{
    return transport_gradient_ghost_record_bytes_ssot();
}
static void transport_gradient_ghost_pack(int index, char *dst)
{
    if(P[index].Type != 0 || index >= N_gas) {memset(dst, 0, transport_gradient_ghost_record_bytes()); return;}
    transport_field_byte_packer packer{dst};
    transport_gradient_ghost_fields(CellP[index], packer);
}
static void transport_gradient_ghost_unpack(int index, const char *src)
{
    if(P[index].Type != 0) {return;}
    transport_field_byte_unpacker unpacker{src};
    transport_gradient_ghost_fields(CellP[index], unpacker);
}
static int transport_gradient_pack_device_guarded(const int *d_slots, char *d_buf, int n, size_t rb)
{
    if(g_substep_run_on_host || g_transport_substep_flush_failed) {return 0;}
    return transport_gradient_ghost_pack_device(d_slots, d_buf, n, rb);
}
static int transport_gradient_unpack_device_guarded(const int *d_slots, const char *d_buf, int n,
                                                    size_t rb, const int *h_slots, int class_id)
{
    if(n == -2) {transport_substep_async_drain("tsub_grad_unpack_host_fb"); return 1;}
    if(g_substep_run_on_host) {return 0;}
    if(g_transport_substep_flush_failed) {return (n == 0) ? 0 : 1;}
    return transport_gradient_ghost_unpack_device(d_slots, d_buf, n, rb, h_slots, class_id);
}
#endif

/* Per-pair cache held in device memory while the sub-steps of one step run:
   - Under HYDRO_PAIR_SUBSTEP_CACHED_GEOM: g_substep_geom stores the 64-byte frozen
     face geometry + signal speed for ONLY the prefix of CSR pairs that execute on
     later sub-steps (s > 0).
   - Fallback (or when HYDRO_PAIR_SUBSTEP_CACHED_GEOM is off): g_substep_vsig stores
     one pair signal speed per CSR entry under GALSF.
   hydro_evaluate_gpu() always calls Kokkos::fence() before returning, so no device
   kernel references these buffers when release() runs. */
static double *g_substep_vsig = NULL;
static struct transport_substep_pair_geom *g_substep_geom = NULL;
static struct transport_substep_pair_geom *g_substep_geom_dev_pool = NULL;
static int64_t g_substep_geom_dev_cap = 0;
static int g_substep_geom_pool_acquiring = 0;
static constexpr size_t GIZMO_SUBSTEP_GEOM_DEV_RETAIN_CAP_BYTES = 2048ULL * 1024ULL * 1024ULL;
static int64_t g_substep_geom_pairs = 0;
static int g_substep_geom_active = 0;
static struct transport_grad_pair_weight *g_substep_grad_weights = NULL;
static struct transport_grad_pair_weight *g_substep_grad_weights_dev_pool = NULL;
static int64_t g_substep_grad_weights_dev_cap = 0;
static int g_substep_grad_weights_pool_acquiring = 0;
static constexpr size_t GIZMO_SUBSTEP_GRAD_DEV_RETAIN_CAP_BYTES = 1024ULL * 1024ULL * 1024ULL;
static int64_t g_substep_grad_weight_pairs = 0;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && !defined(TRANSPORT_GRADIENTS_DIRECT_FASTPATH)
static int *g_level_gradient_neighbors = nullptr;
static size_t g_level_gradient_neighbors_cap = 0;
static constexpr size_t GIZMO_LEVEL_SORT_RETAIN_CAP_BYTES = 256ULL * 1024ULL * 1024ULL;
#endif

extern "C" int transport_substep_geom_pool_trim_if_idle(void)
{
    int trimmed = 0;
    if(!g_substep_geom_pool_acquiring && !(g_substep_geom_active && g_substep_geom == g_substep_geom_dev_pool)
       && g_substep_geom_dev_pool) {
        gizmo_gpu_free_device_unfenced(g_substep_geom_dev_pool);
        g_substep_geom_dev_pool = NULL;
        g_substep_geom_dev_cap = 0;
        trimmed = 1;
    }
    if(!g_substep_grad_weights_pool_acquiring
       && !(g_substep_grad_weights && g_substep_grad_weights == g_substep_grad_weights_dev_pool)
       && g_substep_grad_weights_dev_pool) {
        gizmo_gpu_free_device_unfenced(g_substep_grad_weights_dev_pool);
        g_substep_grad_weights_dev_pool = NULL;
        g_substep_grad_weights_dev_cap = 0;
        trimmed = 1;
    }
    return trimmed;
}

void transport_substep_geom_pool_release_all(void)
{
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && !defined(TRANSPORT_GRADIENTS_DIRECT_FASTPATH)
    free(g_level_gradient_neighbors);
    g_level_gradient_neighbors = nullptr;
    g_level_gradient_neighbors_cap = 0;
#endif
    if(g_substep_geom_dev_pool || g_substep_grad_weights_dev_pool) {
        gizmo_gpu_fence_device();
        if(g_substep_geom_dev_pool) {
            gizmo_gpu_free_device_unfenced(g_substep_geom_dev_pool);
            g_substep_geom_dev_pool = NULL;
            g_substep_geom_dev_cap = 0;
        }
        if(g_substep_grad_weights_dev_pool) {
            gizmo_gpu_free_device_unfenced(g_substep_grad_weights_dev_pool);
            g_substep_grad_weights_dev_pool = NULL;
            g_substep_grad_weights_dev_cap = 0;
        }
    }
    if(!g_substep_run_on_host) {
        g_substep_geom = NULL;
        g_substep_geom_active = 0;
        g_substep_geom_pairs = 0;
        g_substep_grad_weights = NULL;
        g_substep_grad_weight_pairs = 0;
    }
}

/* Release only the local pair-cache buffers (never touches pending async MPI exchanges
 * or kick HBM flush state, so a deferred setup vote cannot discard pending receives). */
static void transport_substep_cache_release_local_buffers(bool device_drained)
{
    if(g_substep_run_on_host) {
        if(g_substep_grad_weights) {free(g_substep_grad_weights); g_substep_grad_weights = NULL;}
        if(g_substep_geom) {free(g_substep_geom); g_substep_geom = NULL;}
        if(g_substep_vsig) {free(g_substep_vsig); g_substep_vsig = NULL;}
    } else {
        const bool free_geom_pool = g_substep_geom_dev_pool
            && (size_t)g_substep_geom_dev_cap * sizeof(struct transport_substep_pair_geom) > GIZMO_SUBSTEP_GEOM_DEV_RETAIN_CAP_BYTES;
        const bool free_grad_pool = g_substep_grad_weights_dev_pool
            && (size_t)g_substep_grad_weights_dev_cap * sizeof(struct transport_grad_pair_weight) > GIZMO_SUBSTEP_GRAD_DEV_RETAIN_CAP_BYTES;
        const bool free_unpooled_grad = g_substep_grad_weights && g_substep_grad_weights != g_substep_grad_weights_dev_pool;
        if(!device_drained && (free_geom_pool || free_grad_pool || free_unpooled_grad || g_substep_vsig)) {
            gizmo_gpu_fence_device();
        }
        if(free_unpooled_grad) {gizmo_gpu_free_device_unfenced(g_substep_grad_weights);}
        g_substep_grad_weights = NULL;
        if(free_grad_pool) {
            gizmo_gpu_free_device_unfenced(g_substep_grad_weights_dev_pool);
            g_substep_grad_weights_dev_pool = NULL;
            g_substep_grad_weights_dev_cap = 0;
        }
        g_substep_geom = NULL;
        if(free_geom_pool) {
            gizmo_gpu_free_device_unfenced(g_substep_geom_dev_pool);
            g_substep_geom_dev_pool = NULL;
            g_substep_geom_dev_cap = 0;
        }
        if(g_substep_vsig) {gizmo_gpu_free_device_unfenced(g_substep_vsig); g_substep_vsig = NULL;}
    }
    g_substep_grad_weight_pairs = 0;
    g_substep_geom_pairs = 0;
    g_substep_geom_active = 0;
    g_substep_run_on_host = 0;
    g_substep_cache_acquired_for_step = 0;
}

static void transport_substep_cache_release(void)
{
    if(ghost_refresh_stride_plan_has_pending_async()) {
        (void)ghost_refresh_stride_plan_finish_async(NULL);
    }
    if(!transport_substep_kick_hbm_flush_and_release(P, CellP)) {g_transport_substep_flush_failed = 1;}
    const bool device_drained = hydro_substep_dev_cache_release();
#ifdef TRANSPORT_SUBSTEP_KICK_INPLACE_GPU
    /* hydro_substep_dev_cache_release() already drained any pending async substep kernel,
     * so invalidating the borrowed dev_active pointer here incurs zero extra fence. */
    transport_substep_kick_inplace_gpu_invalidate();
#endif
    transport_substep_cache_release_local_buffers(device_drained);
}

static int transport_substep_later_row_limit(long long *total_rows_out);

#if defined(HYDRO_PAIR_SUBSTEP_REUSES_RIEMANN) && defined(GALSF)
static void transport_substep_vsig_acquire(void)
{
    const size_t pairs = (size_t)(gizmo_sym_neighbor_list.total_pairs > 0 ? gizmo_sym_neighbor_list.total_pairs : 1);
    const size_t n_act = (size_t)(gizmo_sym_num_active > 0 ? gizmo_sym_num_active : 1);
    const size_t nbytes = pairs * sizeof(double);
    const size_t substep_staging = pairs * sizeof(int) + (n_act + 1) * sizeof(int64_t) + n_act * (sizeof(int) + sizeof(struct hydro_data_out));
    if(g_substep_run_on_host) {
        g_substep_vsig = (double *) malloc(nbytes);
    } else if(gizmo_device_has_room(nbytes + substep_staging, 0.5)) {
        g_substep_vsig = (double *) gizmo_gpu_alloc_device(nbytes, "transport_substep_vsig");
    }
    int got = g_substep_vsig ? 1 : 0, all_got = 0;
    MPI_Allreduce(&got, &all_got, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(!all_got) {
        if(g_substep_vsig) {
            if(g_substep_run_on_host) {free(g_substep_vsig);}
            else                      {gizmo_gpu_free_device(g_substep_vsig);}
            g_substep_vsig = NULL;
        }
        static int reported = 0;
        if(!reported && !got) {
            reported = 1;
            printf("Transport sub-steps (task %d): no %s room for the stored pair signal speeds (%.1f MB); "
                   "every sub-step solves its Riemann problems (reported once)\n",
                   ThisTask, g_substep_run_on_host ? "host" : "device", (double) nbytes / (1024. * 1024.));
        }
    }
}
#endif

struct SubstepCacheLocalAttempt {
    int geom_got = 1;
    int64_t geom_pairs = 0;
    size_t geom_bytes = 0;
    long long total_later_rows = 0;
    int n_rows_later = 0;
    int64_t n_pairs_later = 0;
    int grad_got = 1;
    int64_t grad_pairs = 0;
    size_t grad_bytes = 0;
    size_t pairs = 1;
    size_t substep_staging = 0;
    int staging_overflow = 0;
};

static void transport_substep_compute_staging(size_t &pairs_out, size_t &substep_staging_out, int &staging_overflow_out)
{
    pairs_out = (size_t)(gizmo_sym_neighbor_list.total_pairs > 0 ? gizmo_sym_neighbor_list.total_pairs : 1);
    const size_t n_act = (size_t)(gizmo_sym_num_active > 0 ? gizmo_sym_num_active : 1);
    const size_t max_sz = std::numeric_limits<size_t>::max();
    const size_t per_act_bytes = sizeof(int) + sizeof(struct hydro_data_out);
    staging_overflow_out = 0;
    substep_staging_out = 0;
    if(pairs_out > max_sz / sizeof(int) ||
       n_act > (max_sz / sizeof(int64_t)) - 1 ||
       n_act > max_sz / per_act_bytes) {
        staging_overflow_out = 1;
        return;
    }
    const size_t b_pairs = pairs_out * sizeof(int);
    const size_t b_off = (n_act + 1) * sizeof(int64_t);
    const size_t b_act = n_act * per_act_bytes;
    if(b_pairs > max_sz - b_off || b_pairs + b_off > max_sz - b_act) {
        staging_overflow_out = 1;
    } else {
        substep_staging_out = b_pairs + b_off + b_act;
    }
}

/* Rank-local half of transport_substep_cache_acquire() for All.Transport_Subcycle_N > 1.
 * Allocates/checks prefix pair caches locally without executing any MPI collective. */
extern int hydro_substep_dev_staging_is_warm(int n_act, int64_t n_pairs);

static void transport_substep_cache_try_local_multi(SubstepCacheLocalAttempt &att)
{
    att = SubstepCacheLocalAttempt{};
    transport_substep_cache_release_local_buffers(false);
    g_substep_run_on_host = (hydro_substep_default_space_is_host() == 0
                             && hydro_substep_use_host_omp(gizmo_sym_num_active, gizmo_sym_neighbor_list.total_pairs, All.Transport_Subcycle_N)) ? 1 : 0;
    g_substep_kick_run_on_host = g_substep_run_on_host;
    att.n_rows_later = transport_substep_later_row_limit(&att.total_later_rows);
    att.n_pairs_later = transport_subcycle_prefix_pairs(att.n_rows_later);
    const size_t max_sz = std::numeric_limits<size_t>::max();
    transport_substep_compute_staging(att.pairs, att.substep_staging, att.staging_overflow);
    const size_t staging_need = (!g_substep_run_on_host && !att.staging_overflow
                                 && hydro_substep_dev_staging_is_warm(gizmo_sym_num_active, gizmo_sym_neighbor_list.total_pairs))
        ? 0 : att.substep_staging;
    int staging_room_memo = (staging_need == 0) ? 1 : -1;
    auto staging_has_room = [&]() -> int {
        if(staging_room_memo < 0) {staging_room_memo = gizmo_device_has_room(staging_need, 0.5);}
        return staging_room_memo;
    };
    (void)max_sz;

#if defined(HYDRO_PAIR_SUBSTEP_REUSES_RIEMANN) && defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM)
    {
        struct GeomAcqGuard {
            int &flag;
            explicit GeomAcqGuard(int &f) : flag(f) { flag = 1; }
            ~GeomAcqGuard() { flag = 0; }
        } geom_acq_guard(g_substep_geom_pool_acquiring);
        const size_t max_pairs_geom = max_sz / sizeof(struct transport_substep_pair_geom);
        int64_t n_pairs_geom_req = att.n_pairs_later;
#if defined(COSMIC_RAY_FLUID) && !defined(RT_SOLVER_EXPLICIT) \
    && !(defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_ENERGY)) \
    && !defined(CBE_INTEGRATOR_RADIATION) && (N_CR_PARTICLE_BINS >= 4)
        /* On GPU CR steps, opportunistically cover all sub-step-0 pairs so sub-step 0
         * splits cleanly into scalar face/Riemann + flat (row, CR_bin) flux. If full
         * expansion fails allocation locally, fall back to n_pairs_later before Allreduce. */
        if(!g_substep_run_on_host && gizmo_sym_neighbor_list.total_pairs > n_pairs_geom_req) {
            const int64_t full_pairs = gizmo_sym_neighbor_list.total_pairs;
            if(full_pairs <= (int64_t)max_pairs_geom) {
                const size_t full_bytes = (size_t)full_pairs * sizeof(struct transport_substep_pair_geom);
                if(full_bytes <= max_sz - att.substep_staging) {
                    const bool geom_warm = (g_substep_geom_dev_pool && g_substep_geom_dev_cap >= full_pairs);
                    if(geom_warm ? staging_has_room() : gizmo_device_has_room(full_bytes + staging_need, 0.5)) {
                        n_pairs_geom_req = full_pairs;
                    }
                }
            }
        }
#endif
        int got = 0;
        size_t nbytes = 0;
        for(int attempt = 0; attempt < 2 && !got; attempt++) {
            const int64_t try_pairs = (attempt == 0) ? n_pairs_geom_req : att.n_pairs_later;
            if(attempt == 1 && try_pairs == n_pairs_geom_req) {break;}
            int overflow = (att.staging_overflow || try_pairs < 0 || (size_t)try_pairs > max_pairs_geom) ? 1 : 0;
            const size_t try_bytes = overflow ? 0 : ((size_t)try_pairs * sizeof(struct transport_substep_pair_geom));
            if(!overflow && try_bytes > max_sz - att.substep_staging) {overflow = 1;}
            if(!overflow) {
                if(try_pairs == 0) {
                    got = 1; /* zero-byte prefix is valid and needs no allocation */
                } else if(g_substep_run_on_host) {
                    g_substep_geom = (struct transport_substep_pair_geom *) malloc(try_bytes);
                    got = (g_substep_geom != NULL) ? 1 : 0;
                } else if(g_substep_geom_dev_pool && g_substep_geom_dev_cap >= try_pairs) {
                    if(staging_has_room()) {
                        g_substep_geom = g_substep_geom_dev_pool;
                        got = 1;
                    }
                } else {
                    if(g_substep_geom_dev_pool) {
                        gizmo_gpu_free_device_unfenced(g_substep_geom_dev_pool);
                        g_substep_geom_dev_pool = NULL;
                        g_substep_geom_dev_cap = 0;
                    }
                    if(gizmo_device_has_room(try_bytes + staging_need, 0.5)) {
                        g_substep_geom_dev_pool = (struct transport_substep_pair_geom *)
                            gizmo_gpu_alloc_device(try_bytes, "transport_substep_geom");
                        if(g_substep_geom_dev_pool) {
                            g_substep_geom_dev_cap = try_pairs;
                            g_substep_geom = g_substep_geom_dev_pool;
                            got = 1;
                        }
                    }
                }
            }
            if(got) {
                n_pairs_geom_req = try_pairs;
                nbytes = try_bytes;
            }
        }
        att.geom_got = got;
        att.geom_pairs = n_pairs_geom_req;
        att.geom_bytes = nbytes;
    }
#endif

#ifdef TRANSPORT_GRADIENTS_DIRECT_FASTPATH
    {
        struct GradAcqGuard {
            int &flag;
            explicit GradAcqGuard(int &f) : flag(f) { flag = 1; }
            ~GradAcqGuard() { flag = 0; }
        } grad_acq_guard(g_substep_grad_weights_pool_acquiring);
        const size_t max_pairs_w = max_sz / sizeof(struct transport_grad_pair_weight);
        int64_t n_pairs_grad_req = att.n_pairs_later;
#if defined(COSMIC_RAY_FLUID) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR) \
    && !defined(TRANSPORT_GRADIENTS_FUSE_RT_KAPPAS_GPU) && (N_CR_PARTICLE_BINS >= 4)
        /* On GPU CR steps, opportunistically cache pair weights for all sub-step-0 pairs
         * so flat (row, CR_bin) gradient accumulation never recomputes kernels per bin.
         * If full expansion fails locally, fall back to n_pairs_later. */
        if(!g_substep_run_on_host && gizmo_sym_neighbor_list.total_pairs > n_pairs_grad_req) {
            const int64_t full_pairs = gizmo_sym_neighbor_list.total_pairs;
            if(full_pairs <= (int64_t)max_pairs_w) {
                const size_t full_bytes = (size_t)full_pairs * sizeof(struct transport_grad_pair_weight);
                if(full_bytes <= max_sz - att.substep_staging) {
                    const bool grad_warm = (g_substep_grad_weights_dev_pool && g_substep_grad_weights_dev_cap >= full_pairs);
                    if(grad_warm ? staging_has_room() : gizmo_device_has_room(full_bytes + staging_need, 0.5)) {
                        n_pairs_grad_req = full_pairs;
                    }
                }
            }
        }
#endif
        int got = 0;
        size_t nbytes = 0;
        for(int attempt = 0; attempt < 2 && !got; attempt++) {
            const int64_t try_pairs = (attempt == 0) ? n_pairs_grad_req : att.n_pairs_later;
            if(attempt == 1 && try_pairs == n_pairs_grad_req) {break;}
            int overflow = (att.staging_overflow || try_pairs < 0 || (size_t)try_pairs > max_pairs_w) ? 1 : 0;
            const size_t try_bytes = overflow ? 0 : ((size_t)try_pairs * sizeof(struct transport_grad_pair_weight));
            size_t req_bytes = 0;
            if(!overflow) {
                if(try_bytes > max_sz - att.substep_staging) {
                    overflow = 1;
                } else {
                    req_bytes = try_bytes + staging_need;
                }
            }
            if(!overflow) {
                if(try_pairs == 0) {
                    got = 1;
                } else if(g_substep_run_on_host) {
                    g_substep_grad_weights = (struct transport_grad_pair_weight *) malloc(try_bytes);
                    got = (g_substep_grad_weights != NULL) ? 1 : 0;
                } else if(g_substep_grad_weights_dev_pool && g_substep_grad_weights_dev_cap >= try_pairs) {
                    if(staging_has_room()) {
                        g_substep_grad_weights = g_substep_grad_weights_dev_pool;
                        got = 1;
                    }
                } else {
                    const size_t pool_bytes = g_substep_grad_weights_dev_pool
                        ? (size_t)g_substep_grad_weights_dev_cap * sizeof(struct transport_grad_pair_weight) : 0;
                    const size_t delta_bytes = (req_bytes > pool_bytes) ? (req_bytes - pool_bytes) : 0;
                    if(gizmo_device_has_room(delta_bytes, 0.5)) {
                        if(g_substep_grad_weights_dev_pool) {
                            gizmo_gpu_free_device_unfenced(g_substep_grad_weights_dev_pool);
                            g_substep_grad_weights_dev_pool = NULL;
                            g_substep_grad_weights_dev_cap = 0;
                        }
                        if(gizmo_device_has_room(req_bytes, 0.5)) {
                            g_substep_grad_weights_dev_pool = (struct transport_grad_pair_weight *)
                                gizmo_gpu_alloc_device(try_bytes, "transport_grad_weights");
                            if(g_substep_grad_weights_dev_pool) {
                                g_substep_grad_weights_dev_cap = try_pairs;
                                g_substep_grad_weights = g_substep_grad_weights_dev_pool;
                                got = 1;
                            }
                        }
                    }
                }
            }
            if(got) {
                n_pairs_grad_req = try_pairs;
                nbytes = try_bytes;
            }
        }
        att.grad_got = got;
        att.grad_pairs = n_pairs_grad_req;
        att.grad_bytes = nbytes;
    }
#endif
}

/* Collective/post-vote half of transport_substep_cache_acquire() for All.Transport_Subcycle_N > 1. */
static void transport_substep_cache_finalize_multi(const SubstepCacheLocalAttempt &att, int all_geom_got, int use_grad_weights)
{
    size_t prior_cache_bytes = 0;
    const size_t max_sz = std::numeric_limits<size_t>::max();
    (void)max_sz; (void)all_geom_got; (void)use_grad_weights;
#ifdef HYDRO_PAIR_SUBSTEP_REUSES_RIEMANN
#ifdef HYDRO_PAIR_SUBSTEP_CACHED_GEOM
    if(all_geom_got) {
        g_substep_geom_pairs = att.geom_pairs;
        g_substep_geom_active = 1;
        prior_cache_bytes = g_substep_run_on_host ? 0 : att.geom_bytes;
    } else {
        if(g_substep_run_on_host) {
            if(g_substep_geom) {free(g_substep_geom); g_substep_geom = NULL;}
        } else {
            g_substep_geom = NULL;
            if(g_substep_geom_dev_pool) {
                gizmo_gpu_free_device_unfenced(g_substep_geom_dev_pool);
                g_substep_geom_dev_pool = NULL;
                g_substep_geom_dev_cap = 0;
            }
        }
        static int geom_reported = 0;
        if(!geom_reported && (!att.geom_got || (!g_substep_run_on_host && ThisTask == 0))) {
            geom_reported = 1;
            printf("Transport sub-steps (task %d): %s for cached pair geometry (%.1f MB for %lld prefix pairs); "
                   "falling back to standard sub-step path (reported once)\n",
                   ThisTask, !att.geom_got ? "no room" : "peer lacked room",
                   (double) att.geom_bytes / (1024. * 1024.), (long long) att.n_pairs_later);
        }
    }
#endif
#ifdef GALSF
    if(!g_substep_geom_active) {
        transport_substep_vsig_acquire();
        if(g_substep_vsig && !g_substep_run_on_host && att.pairs <= max_sz / sizeof(double)) {
            prior_cache_bytes = att.pairs * sizeof(double);
        }
    }
#endif
#endif

#ifdef TRANSPORT_GRADIENTS_DIRECT_FASTPATH
    if(use_grad_weights) {
        g_substep_grad_weight_pairs = att.grad_pairs;
        if(!g_substep_run_on_host) {prior_cache_bytes += att.grad_bytes;}
    } else {
        if(g_substep_run_on_host) {
            if(g_substep_grad_weights) {free(g_substep_grad_weights); g_substep_grad_weights = NULL;}
        } else {
            g_substep_grad_weights = NULL;
            if(g_substep_grad_weights_dev_pool) {
                gizmo_gpu_free_device_unfenced(g_substep_grad_weights_dev_pool);
                g_substep_grad_weights_dev_pool = NULL;
                g_substep_grad_weights_dev_cap = 0;
            }
        }
        static int grad_w_reported = 0;
        if(!grad_w_reported && (!att.grad_got || (!g_substep_run_on_host && ThisTask == 0))) {
            grad_w_reported = 1;
            printf("Transport sub-steps (task %d): %s for cached gradient pair weights (%lld pairs); "
                   "falling back to direct gradient recomputation (reported once)\n",
                   ThisTask, !att.grad_got ? "no room" : "peer lacked room", (long long) att.grad_pairs);
        }
    }
#endif
    if(!g_substep_run_on_host) {
        const int n_slots = IMAX(NumPart, ghost_get_num_local() + ghost_get_num_ghosts());
        hydro_substep_dev_cache_acquire(n_slots, ghost_get_num_ghosts(), att.total_later_rows,
                                        gizmo_sym_num_active, gizmo_sym_neighbor_list.total_pairs,
                                        att.n_rows_later,
                                        gizmo_sym_active_indices,
                                        gizmo_sym_csr_offsets(),
                                        gizmo_sym_neighbor_list.neighbors,
                                        transport_device_csr_neighbors(), att.n_pairs_later, prior_cache_bytes);
    }
}

/* Collective setup poll replacing standalone run:transport_subcycle_setup when
 * All.Transport_Subcycle_N > 1: fuses the controlled-stop poll with the sub-step
 * pair-cache admission vote(s) into a single StepControlReduction Allreduce. */
void transport_subcycle_setup_poll(const char *poll_site)
{
    const int already_polled = g_tsub_setup_stop_polled;
    g_tsub_setup_stop_polled = 0;
    gizmo_stop_poll_local_drains();
    if(All.Transport_Subcycle_N <= 1) {
        if(!already_polled) {
            gizmo_exit_bad_stop_if_requested(poll_site);
        }
        return;
    }
    cpu_charge(CPU_TRANSPORT_SYNC, measure_time());
    const int has_pending_async = ghost_refresh_stride_plan_has_pending_async() ? 1 : 0;
    const int local_stop = (gizmo_controlled_stop_local_reason() != NULL) ? 1 : 0;
    SubstepCacheLocalAttempt att{};
    if(!local_stop && !has_pending_async) {
        transport_substep_cache_try_local_multi(att);
    } else {
        att.geom_got = 0;
        att.grad_got = 0;
    }
    cpu_charge(CPU_TRANSPORT_FLUX1, measure_time());
    StepControlReduction vote{};
    vote.max[0] = (att.geom_got == 0) ? 1LL : 0LL;
    vote.max[1] = (att.grad_got == 0) ? 1LL : 0LL;
    vote.max[2] = (long long)has_pending_async;
    gizmo_reduce_step_control(vote);
    cpu_charge(CPU_TRANSPORT_SYNC, measure_time());
    if(vote.stop != 0) {
        transport_substep_cache_release();
        gizmo_exit_bad_stop_if_requested(poll_site);
        return;
    }
    if(vote.max[2] != 0) {
        /* Leave any pending async exchange intact for exchange_fluxes(0) to unpack with
         * &transport_record; release only speculative local cache buffers here. */
        transport_substep_cache_release_local_buffers(false);
        return;
    }
    const int all_geom_got = (vote.max[0] == 0) ? 1 : 0;
#ifdef TSUB_CR_GPU_PIPELINE_ELIGIBLE
    const int use_grad_weights = att.grad_got;
#else
    const int use_grad_weights = (vote.max[1] == 0) ? 1 : 0;
#endif
    transport_substep_cache_finalize_multi(att, all_geom_got, use_grad_weights);
    g_substep_cache_acquired_for_step = 1;
    cpu_charge(CPU_TRANSPORT_FLUX1, measure_time());
}

/* Collective (every rank runs the same sub-steps). Acquires prefix-only pair
 * caches when eligible:
 *  1) g_substep_geom (48 B/pair RT-only, 64 B/pair under COSMIC_RAY_FLUID) under
 *     HYDRO_PAIR_SUBSTEP_CACHED_GEOM, falling back collectively to g_substep_vsig
 *     under GALSF if any rank lacks room;
 *  2) g_substep_grad_weights (24 B/pair) under TRANSPORT_GRADIENTS_DIRECT_FASTPATH.
 *     The eligible CR device pipeline treats these weights as rank-local scratch.
 *     With no weights, the direct gradient kernel recomputes them. Both paths
 *     publish the same gradient record over the same scheduled row prefix. */
static void transport_substep_cache_acquire(void)
{
    transport_substep_cache_release();
    if(All.Transport_Subcycle_N > 1) {
        SubstepCacheLocalAttempt att{};
        transport_substep_cache_try_local_multi(att);
        int all_geom_got = att.geom_got;
        int use_grad_weights = att.grad_got;
#if defined(HYDRO_PAIR_SUBSTEP_REUSES_RIEMANN) && defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM)
        MPI_Allreduce(&att.geom_got, &all_geom_got, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
#if defined(TRANSPORT_GRADIENTS_DIRECT_FASTPATH) && !defined(TSUB_CR_GPU_PIPELINE_ELIGIBLE)
        MPI_Allreduce(&att.grad_got, &use_grad_weights, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
        transport_substep_cache_finalize_multi(att, all_geom_got, use_grad_weights);
        g_substep_cache_acquired_for_step = 1;
        return;
    }
    /* Choose the flux backend first. Compact HBM admission also checks whether the
     * available pools or the active work can support its cell and geometry cache. */
    g_substep_run_on_host = (hydro_substep_default_space_is_host() == 0
                             && hydro_substep_use_host_omp(gizmo_sym_num_active, gizmo_sym_neighbor_list.total_pairs, All.Transport_Subcycle_N)) ? 1 : 0;
    g_substep_kick_run_on_host = g_substep_run_on_host;
    if(g_substep_run_on_host || hydro_substep_default_space_is_host()) {return;}
    long long total_later_rows = 0;
    const int n_rows_later = transport_substep_later_row_limit(&total_later_rows);
    const int64_t n_pairs_later = transport_subcycle_prefix_pairs(n_rows_later);
    const size_t max_sz = std::numeric_limits<size_t>::max();
    size_t pairs = 1, substep_staging = 0;
    int staging_overflow = 0;
    transport_substep_compute_staging(pairs, substep_staging, staging_overflow);
    size_t prior_cache_bytes = 0;
    (void)pairs; (void)n_pairs_later; (void)staging_overflow; (void)substep_staging; (void)prior_cache_bytes;

#if defined(HYDRO_PAIR_SUBSTEP_REUSES_RIEMANN) && defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(TSUB_CR_GPU_PIPELINE_ELIGIBLE)
    if(All.Transport_Subcycle_N == 1 && !g_substep_run_on_host && !hydro_substep_default_space_is_host()
       && !staging_overflow && gizmo_sym_neighbor_list.total_pairs > 0) {
        /* Rank-local pooled pair geometry for single-substep CR GPU steps so sub-step 0
         * can run the zero-spill HydroPairRowsGeomTeam + HydroSubstepCachedCrBinTeam pair
         * with zero MPI_Allreduce; local headroom refusal falls back cleanly to HydroPairRows<true>. */
        struct GeomAcqGuard {
            int &flag;
            explicit GeomAcqGuard(int &f) : flag(f) { flag = 1; }
            ~GeomAcqGuard() { flag = 0; }
        } geom_acq_guard(g_substep_geom_pool_acquiring);
        const size_t max_pairs_geom = max_sz / sizeof(struct transport_substep_pair_geom);
        const int64_t full_pairs = gizmo_sym_neighbor_list.total_pairs;
        if(full_pairs <= (int64_t)max_pairs_geom) {
            const int64_t cap_pairs = ((size_t)full_pairs <= max_pairs_geom - ((size_t)full_pairs >> 2))
                ? (full_pairs + (full_pairs >> 2)) : full_pairs;
            const size_t cap_bytes = (size_t)cap_pairs * sizeof(struct transport_substep_pair_geom);
            if(cap_bytes <= max_sz - substep_staging) {
                const size_t staging_need = hydro_substep_dev_staging_is_warm(
                    gizmo_sym_num_active, gizmo_sym_neighbor_list.total_pairs) ? 0 : substep_staging;
                const size_t req_bytes = cap_bytes + staging_need;
                if(g_substep_geom_dev_pool && g_substep_geom_dev_cap >= full_pairs) {
                    if(staging_need == 0 || gizmo_device_has_room(staging_need, 0.5)) {
                        g_substep_geom = g_substep_geom_dev_pool;
                    }
                } else {
                    const size_t pool_bytes = g_substep_geom_dev_pool
                        ? (size_t)g_substep_geom_dev_cap * sizeof(struct transport_substep_pair_geom) : 0;
                    const size_t delta_bytes = (req_bytes > pool_bytes) ? (req_bytes - pool_bytes) : 0;
                    if(gizmo_device_has_room(delta_bytes, 0.5)) {
                        if(g_substep_geom_dev_pool) {
                            gizmo_gpu_free_device_unfenced(g_substep_geom_dev_pool);
                            g_substep_geom_dev_pool = NULL;
                            g_substep_geom_dev_cap = 0;
                        }
                        if(gizmo_device_has_room(req_bytes, 0.5)) {
                            g_substep_geom_dev_pool = (struct transport_substep_pair_geom *)
                                gizmo_gpu_alloc_device(cap_bytes, "transport_substep_geom");
                            if(g_substep_geom_dev_pool) {
                                g_substep_geom_dev_cap = cap_pairs;
                                g_substep_geom = g_substep_geom_dev_pool;
                            }
                        }
                    }
                }
                if(g_substep_geom != NULL) {
                    g_substep_geom_pairs = full_pairs;
                    g_substep_geom_active = 1;
                    prior_cache_bytes = (size_t)full_pairs * sizeof(struct transport_substep_pair_geom);
                }
            }
        }
    }
#endif

#if defined(TRANSPORT_GRADIENTS_DIRECT_FASTPATH) && defined(TSUB_CR_GPU_PIPELINE_ELIGIBLE) \
    && defined(COSMIC_RAY_FLUID) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR) \
    && !defined(TRANSPORT_GRADIENTS_FUSE_RT_KAPPAS_GPU) && (N_CR_PARTICLE_BINS >= 4)
    if(All.Transport_Subcycle_N == 1 && !g_substep_run_on_host && !hydro_substep_default_space_is_host()
       && !staging_overflow && gizmo_sym_neighbor_list.total_pairs > 0) {
        /* Rank-local pooled gradient pair weights for single-substep CR GPU steps so round-0
         * gradient refresh runs TransportGradCrWeightsTeam with zero MPI_Allreduce. */
        struct GradAcqGuard {
            int &flag;
            explicit GradAcqGuard(int &f) : flag(f) { flag = 1; }
            ~GradAcqGuard() { flag = 0; }
        } grad_acq_guard(g_substep_grad_weights_pool_acquiring);
        const size_t max_pairs_w = max_sz / sizeof(struct transport_grad_pair_weight);
        const int64_t full_pairs = gizmo_sym_neighbor_list.total_pairs;
        if(full_pairs <= (int64_t)max_pairs_w) {
            const int64_t cap_pairs = ((size_t)full_pairs <= max_pairs_w - ((size_t)full_pairs >> 2))
                ? (full_pairs + (full_pairs >> 2)) : full_pairs;
            const size_t cap_bytes = (size_t)cap_pairs * sizeof(struct transport_grad_pair_weight);
            if(cap_bytes <= max_sz - substep_staging) {
                const size_t staging_need = hydro_substep_dev_staging_is_warm(
                    gizmo_sym_num_active, gizmo_sym_neighbor_list.total_pairs) ? 0 : substep_staging;
                const size_t req_bytes = cap_bytes + staging_need;
                if(g_substep_grad_weights_dev_pool && g_substep_grad_weights_dev_cap >= full_pairs) {
                    if(staging_need == 0 || gizmo_device_has_room(staging_need, 0.5)) {
                        g_substep_grad_weights = g_substep_grad_weights_dev_pool;
                    }
                } else {
                    const size_t pool_bytes = g_substep_grad_weights_dev_pool
                        ? (size_t)g_substep_grad_weights_dev_cap * sizeof(struct transport_grad_pair_weight) : 0;
                    const size_t delta_bytes = (req_bytes > pool_bytes) ? (req_bytes - pool_bytes) : 0;
                    if(gizmo_device_has_room(delta_bytes, 0.5)) {
                        if(g_substep_grad_weights_dev_pool) {
                            gizmo_gpu_free_device_unfenced(g_substep_grad_weights_dev_pool);
                            g_substep_grad_weights_dev_pool = NULL;
                            g_substep_grad_weights_dev_cap = 0;
                        }
                        if(gizmo_device_has_room(req_bytes, 0.5)) {
                            g_substep_grad_weights_dev_pool = (struct transport_grad_pair_weight *)
                                gizmo_gpu_alloc_device(cap_bytes, "transport_grad_weights");
                            if(g_substep_grad_weights_dev_pool) {
                                g_substep_grad_weights_dev_cap = cap_pairs;
                                g_substep_grad_weights = g_substep_grad_weights_dev_pool;
                            }
                        }
                    }
                }
                if(g_substep_grad_weights != NULL) {
                    g_substep_grad_weight_pairs = full_pairs;
                    prior_cache_bytes += (size_t)full_pairs * sizeof(struct transport_grad_pair_weight);
                }
            }
        }
    }
#endif
    if(!g_substep_run_on_host) {
        const int n_slots = IMAX(NumPart, ghost_get_num_local() + ghost_get_num_ghosts());
        hydro_substep_dev_cache_acquire(n_slots, ghost_get_num_ghosts(), total_later_rows,
                                        gizmo_sym_num_active, gizmo_sym_neighbor_list.total_pairs,
                                        n_rows_later,
                                        gizmo_sym_active_indices,
                                        gizmo_sym_csr_offsets(),
                                        gizmo_sym_neighbor_list.neighbors,
                                        transport_device_csr_neighbors(), n_pairs_later, prior_cache_bytes);
    }
    g_substep_cache_acquired_for_step = 1;
}

/* Collective. The ghost pool could not be refreshed in place: re-import it and rebuild the shared
   list (charged to the topology), which also drops the stored pair caches. The rows keep their
   order (the list is rebuilt from gizmo_sym_active_indices), so per-cell levels stay valid. */
static void transport_substep_rebuild_topology(void)
{
    transport_substep_async_drain("transport_substep_rebuild_topology");
    ghost_writeback_finish_wakeup_prezeroed_gpu_async();
    tsub_hbm_mirror_invalidate();
    g_substep_ghosts_compact_only = 0;
    g_tsub_inactive_grads_certified = false;
    g_substep_cache_acquired_for_step = 0;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    g_tsub_tdt_precomputed_in_restore = 0;
    g_tsub_prune_vote_deferred = 0;
    g_tsub_prune_any_active_local = 0;
    g_tsub_prune_failed_local = 0;
#endif
    g_transport_pair_starts.clear();
    g_transport_rows.gpu_sorted = false;
    g_transport_rows.any_reordered = true;
#if defined(TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE) || defined(TRANSPORT_SUBCYCLE_CELL_LEVELS)
    transport_subcycle_gpu_finish_setup();
#endif
    /* Flush any GPU-resident HBM kick state into P/CellP BEFORE re-importing ghosts,
     * and poll collectively so a flush failure stops cleanly before exporting partial state. */
    if(!transport_substep_kick_hbm_flush_and_release(P, CellP)) {g_transport_substep_flush_failed = 1;}
    (void)transport_require_host_rows(TransportHostRows::Refresh);
    gizmo_exit_bad_stop_if_requested("transport_substep:after_kick_flush");
    const double gsl_safety = gizmo_ghost_safety_factor();
    const int run_on_host = g_substep_run_on_host;
    transport_substep_cache_release();   /* drains the last reader of the borrowed CSR */
    g_substep_run_on_host = run_on_host;  /* re-import keeps the original active rows */
    gizmo_gradients_refresh_symlist(gsl_safety, gsl_safety, false, 0, NULL);
    g_tsub_inactive_grads_certified = (gizmo_controlled_stop_local_reason() == NULL);
    cpu_charge(CPU_TRANSPORT_TOPO, measure_time());   /* a rebuilt topology, not a refresh */
}

/* Collective safety net when transport_subcycle_reuse_kept_topology() used two-tier compact
 * ghost restore: if any rank takes a non-compact path (host dispatch, geom fallback, or
 * declined pack_first), refresh full ghost values before hydro_evaluate_gpu() executes.
 * Returns 1 if a full topology rebuild was required (caller must drop cached/direct flags). */
static int transport_substep_ensure_full_ghosts_if_needed(int need_full_local)
{
    if(NTask <= 1 || !g_substep_ghosts_compact_only) {return 0;}
    int any_need = 0;
    MPI_Allreduce(&need_full_local, &any_need, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(!any_need) {return 0;}
    g_substep_ghosts_compact_only = 0;
    if(ghost_refresh_values() != GHOST_REFRESH_OK) {
        transport_substep_rebuild_topology();
        return 1;
    }
    return 0;
}

#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
/* ===== PER-CELL SUB-STEP LEVELS (TRANSPORT_SUBCYCLE_PER_CELL_LEVELS) =====================================
   Each active gas cell updates once every k_i sub-steps (k_i a power of two), each update covering k_i
   sub-steps of its own hydro step (fewer at the end of the step). k_i follows from the smallest transport
   step of the cell and its neighbours in the shared list, and neighbouring active cells differ by at most a
   factor 2. The rows of the shared list are sorted by k_i, so the cells updating at sub-step s (s = 0: all)
   are the first transport_level_rows_at(s) rows, and every consumer of the list takes that prefix. A cell that
   does not update at s presents the values of its last update, as a hydro-inactive neighbour does. N is the
   step's number of sub-steps (run.cc, set before the hydro pass); the sub-steps at which no cell on any rank
   updates (those that are not multiples of the smallest k_i anywhere) are skipped. */
static std::vector<int> g_level_slot_stride;   /* k_i by particle slot (local and ghost) across the sub-step loop; zero otherwise */
static std::vector<int> g_level_touched_rows;
/* Retained host scratch: these arrays grow with the largest active topology and are
 * deliberately kept across calls, just like g_level_touched_rows. */
static std::vector<int> g_level_row_order;
static std::vector<int64_t> g_level_old_offsets;
static int g_level_ghost_begin = 0, g_level_ghost_end = 0;
static int g_level_ghost_strides_valid = 0;    /* 1 iff strides match on owner & ghost for g_level_ghost_epoch */
static int g_level_host_strides_populated = 0; /* 1 iff g_level_slot_stride[] holds live host strides on this rank */
static int g_level_host_strides_uniform = 0;   /* 1 iff ALL ranks hold live host strides (collective-safe for filtered fallback) */
static int g_level_host_sends_dirty = 0;       /* 1 iff prepare_host_pack wrote boundary slots into g_level_slot_stride[] */
static unsigned long long g_level_ghost_epoch = 0;
static struct transport_level_rows g_level_rows = {0, 1, {0}};
static int g_level_round_step = 1;
static unsigned int g_level_overlap_class_mask = 0u; /* bit c set when any rank has enough rows in classes <= c for overlap */
static constexpr int TSUB_OVERLAP_MIN_ROWS_PER_RANK = 8192;

static void transport_level_clear_strides(void)
{
    int *strides = g_level_slot_stride.data();
    const int *touched = g_level_touched_rows.data();
    const int n_rows = (int)g_level_touched_rows.size();
    if(g_level_host_sends_dirty) {
        std::fill(g_level_slot_stride.begin(), g_level_slot_stride.end(), 0);
        g_level_host_sends_dirty = 0;
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n_rows))
#endif
        for(int aa = 0; aa < n_rows; aa++) {strides[touched[aa]] = 0;}
        if(g_level_ghost_end > g_level_ghost_begin) {
            std::fill(strides + g_level_ghost_begin, strides + g_level_ghost_end, 0);
        }
    }
    g_level_touched_rows.clear();
    g_level_ghost_begin = g_level_ghost_end = 0;
    g_level_ghost_strides_valid = 0;
    g_level_host_strides_populated = 0;
    g_level_host_strides_uniform = 0;
    g_level_class_pair_end_valid = false;
    g_level_overlap_class_mask = 0u;
    ghost_refresh_stride_plan_clear();
}

struct transport_level_ghost_filter_ctx {
    int s_a;   /* >= 0: include cells with stride > 0 && (s_a & (stride - 1)) == 0 */
    int s_b;   /* >= 0: OR (s_b & (stride - 1)) == 0; < 0: unused */
};

static int transport_level_ghost_filter(int slot, const void *vctx)
{
    const struct transport_level_ghost_filter_ctx *ctx = (const struct transport_level_ghost_filter_ctx *)vctx;
    const int stride = (slot >= 0 && slot < (int)g_level_slot_stride.size()) ? g_level_slot_stride[slot] : 0;
    if(stride <= 0) {return 0;}
    if((ctx->s_a & (stride - 1)) == 0) {return 1;}
    if(ctx->s_b >= 0 && (ctx->s_b & (stride - 1)) == 0) {return 1;}
    return 0;
}

int transport_subcycle_round_step(void) {return g_level_round_step;}
static int transport_subcycle_last_round(int transport_sub) {return transport_sub + g_level_round_step >= All.Transport_Subcycle_N;}

static int transport_level_floor_log2(int k) {int l = 0; while(k > 1) {k >>= 1; l++;} return l;}

/* Shared stride-plan class index for the cells that updated on producing round s
 * (s == 0: all classes; s > 0: floor_log2(s & -s)). Used identically by both the
 * synchronous refresh and the single-stream boundary-first overlap. */
static inline int transport_level_stride_class_for_round(int s)
{
    return (s <= 0) ? (g_level_rows.n_classes - 1) : transport_level_floor_log2(s & (-s));
}

static int transport_level_overlap_class(int transport_sub)
{
#if defined(TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE) && !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS)
    if(!transport_subcycle_last_round(transport_sub) && NTask > 1 && g_level_ghost_strides_valid
       && ghost_provenance_epoch() == g_level_ghost_epoch
       && transport_substep_ghost_record_bytes() == TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE_BYTES) {
        const int c = transport_level_stride_class_for_round(transport_sub);
        const int c_chk = (c >= g_level_rows.n_classes) ? (g_level_rows.n_classes - 1) : c;
        if(c_chk >= 0 && c_chk < TRANSPORT_LEVEL_MAX_CLASSES && (g_level_overlap_class_mask & (1u << c_chk))) {
            return c;
        }
    }
#else
    (void)transport_sub;
#endif
    return -1;
}

/* the number of rows updating at sub-step s: every row at s = 0, else the rows with k_i <= the largest power of two dividing s */
static int transport_level_rows_at(int transport_sub)
{
    if(g_level_rows.n_classes <= 0 || transport_sub <= 0) {return gizmo_sym_num_active;}
    const int c = transport_level_floor_log2(transport_sub & (-transport_sub));
    return (c < g_level_rows.n_classes) ? g_level_rows.row_end[c] : gizmo_sym_num_active;
}

/* Freeze the value and gradient schedules for this round. The value wire
 * carries the previous update prefix, the gradient wire their union. */
struct TransportRoundRefresh {
    int now;
    int previous;
    int value_class;
    int gradient_class;
    int active_rows;
    int gradient_rows;
};

static TransportRoundRefresh transport_round_refresh(int now)
{
    const int previous = now > 0 ? now - g_level_round_step : -1;
    const int current_class = transport_level_stride_class_for_round(now);
    const int value_class = previous >= 0 ? transport_level_stride_class_for_round(previous) : -1;
    const int rows = transport_level_rows_at(now);
    const int gradient_rows = previous >= 0 ? IMAX(rows, transport_level_rows_at(previous)) : rows;
    return {now, previous, value_class, IMAX(current_class, value_class), rows, gradient_rows};
}

/* the row table for sub-step s (how many sub-steps each row's update covers) */
static struct transport_level_rows transport_level_rows_for(int transport_sub)
{
    struct transport_level_rows rows = g_level_rows;
    rows.sub_steps_left = All.Transport_Subcycle_N - transport_sub;
    return rows;
}

/* Stable stride-class permutation. Keep logical pair indices contiguous for
 * prefix-sized geometry/signal caches while resolving each row's physical
 * start separately. The external gradient CSR requires contiguous rows. */
static bool transport_level_sort_rows(int n_classes, int *row_order,
                                      const int *old_active, int64_t *old_offsets,
                                      int *gradient_neighbors)
{
    const int n_rows = gizmo_sym_num_active;
    int n_class[TRANSPORT_LEVEL_MAX_CLASSES] = {0};
    int nblk = 1;
    const int row_threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n_rows);
#ifdef _OPENMP
    if(row_threaded) {nblk = omp_get_max_threads();}
#endif
    if(nblk < 1) {nblk = 1;}
    if(nblk > 128) {nblk = 128;}

    int blk_class[128][TRANSPORT_LEVEL_MAX_CLASSES];
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1) num_threads(nblk) if(row_threaded && nblk > 1)
#endif
    for(int blk = 0; blk < nblk; blk++) {
        int local_cnt[TRANSPORT_LEVEL_MAX_CLASSES] = {0};
        const int lo = (int)((long long)n_rows * blk / nblk);
        const int hi = (int)((long long)n_rows * (blk + 1) / nblk);
        for(int aa = lo; aa < hi; aa++) {
            const int c = transport_level_floor_log2(g_level_slot_stride[gizmo_sym_active_indices[aa]]);
            local_cnt[c]++;
        }
        for(int c = 0; c < n_classes; c++) {blk_class[blk][c] = local_cnt[c];}
    }
    for(int blk = 0; blk < nblk; blk++) {
        for(int c = 0; c < n_classes; c++) {n_class[c] += blk_class[blk][c];}
    }

    int first_of_class[TRANSPORT_LEVEL_MAX_CLASSES], sum = 0, n_occupied = 0;
    for(int c = 0; c < n_classes; c++) {first_of_class[c] = sum; sum += n_class[c]; g_level_rows.row_end[c] = sum; if(n_class[c] > 0) {n_occupied++;}}
    g_level_rows.n_classes = n_classes;
    if(n_occupied <= 1) {
        g_tsub_topo_diag.single_cls++;
        return true;
    }

    /* Each block owns disjoint positions and preserves its canonical row order. */
    for(int c = 0; c < n_classes; c++) {
        int cur = first_of_class[c];
        for(int blk = 0; blk < nblk; blk++) {
            const int cnt = blk_class[blk][c];
            blk_class[blk][c] = cur;
            cur += cnt;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1) num_threads(nblk) if(row_threaded && nblk > 1)
#endif
    for(int blk = 0; blk < nblk; blk++) {
        int cur[TRANSPORT_LEVEL_MAX_CLASSES];
        for(int c = 0; c < n_classes; c++) {cur[c] = blk_class[blk][c];}
        const int lo = (int)((long long)n_rows * blk / nblk);
        const int hi = (int)((long long)n_rows * (blk + 1) / nblk);
        for(int aa = lo; aa < hi; aa++) {
            const int c = transport_level_floor_log2(g_level_slot_stride[gizmo_sym_active_indices[aa]]);
            row_order[cur[c]++] = aa;
        }
    }

    int64_t *offsets = gizmo_sym_csr_offsets();
    int *neighbors = gizmo_sym_neighbor_list.neighbors;
    memcpy(old_offsets, offsets, ((size_t)n_rows + 1) * sizeof(int64_t));
    int64_t block_pairs[129] = {};
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1) num_threads(nblk) if(row_threaded && nblk > 1)
#endif
    for(int blk = 0; blk < nblk; blk++) {
        const int lo = (int)((long long)n_rows * blk / nblk);
        const int hi = (int)((long long)n_rows * (blk + 1) / nblk);
        int64_t sum = 0;
        for(int r = lo; r < hi; r++) {
            const int aa = row_order[r];
            sum += old_offsets[aa + 1] - old_offsets[aa];
        }
        block_pairs[blk + 1] = sum;
    }
    for(int blk = 1; blk <= nblk; blk++) {block_pairs[blk] += block_pairs[blk - 1];}
    offsets[0] = 0;
    int64_t *pair_starts = g_transport_pair_starts.empty() ? nullptr : g_transport_pair_starts.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1) num_threads(nblk) if(row_threaded && nblk > 1)
#endif
    for(int blk = 0; blk < nblk; blk++) {
        const int lo = (int)((long long)n_rows * blk / nblk);
        const int hi = (int)((long long)n_rows * (blk + 1) / nblk);
        int64_t cur = block_pairs[blk];
        for(int r = lo; r < hi; r++) {
            const int aa = row_order[r];
            const int64_t begin = old_offsets[aa], len = old_offsets[aa + 1] - begin;
            gizmo_sym_active_indices[r] = old_active[aa];
            if(pair_starts) {pair_starts[r] = begin;}
            if(gradient_neighbors && len > 0) {
                memcpy(gradient_neighbors + cur, neighbors + begin, (size_t)len * sizeof(int));
            }
            cur += len;
            offsets[r + 1] = cur;
        }
    }
    if(gradient_neighbors) {
        gizmo_sym_neighbor_list_device.num_active = -1;
        memcpy(neighbors, gradient_neighbors, (size_t)offsets[n_rows] * sizeof(int));
    }
    return false;
}

static bool transport_level_rows_already_sorted(int n_rows)
{
    int previous_class = -1;
    for(int aa = 0; aa < n_rows; aa++) {
        const int c = transport_level_floor_log2(g_level_slot_stride[gizmo_sym_active_indices[aa]]);
        if(c < previous_class) {return false;}
        previous_class = c;
    }
    return true;
}

static void transport_level_set_row_ends(int n_classes, const int *class_counts)
{
    int cumulative = 0;
    g_level_rows.n_classes = n_classes;
    for(int c = 0; c < n_classes; c++) {
        cumulative += class_counts[c];
        g_level_rows.row_end[c] = cumulative;
    }
}

/* ghost records: a cell's transport step, and its stride */
static size_t transport_level_tdt_bytes(void) {return sizeof(CellP[0].Transport_Dt_Subcycle);}
static void transport_level_tdt_pack(int index, char *dst)
{
    if(P[index].Type != 0 || index >= N_gas) {memset(dst, 0, transport_level_tdt_bytes()); return;}
    memcpy(dst, &CellP[index].Transport_Dt_Subcycle, transport_level_tdt_bytes());
}
static void transport_level_tdt_unpack(int index, const char *src)
{
    if(P[index].Type != 0) {return;}
    memcpy(&CellP[index].Transport_Dt_Subcycle, src, transport_level_tdt_bytes());
}
static int g_level_gpu_active_host = 0;
static std::atomic<int> g_level_host_ghosts_dirty{0};
static void transport_level_stride_prepare_host_pack(void)
{
    if(g_level_gpu_active_host) {
        int n_send = 0;
        const int *send_slots = ghost_get_send_home_idx(&n_send);
        g_level_host_sends_dirty = 1;
        (void)transport_level_gpu_export_strides(send_slots, g_level_slot_stride.data(), false, false);
    }
}
static void transport_level_stride_pack(int index, char *dst)
{
    int k = (index >= 0 && index < (int)g_level_slot_stride.size()) ? g_level_slot_stride[index] : 0;
    memcpy(dst, &k, sizeof(int));
}
static void transport_level_stride_unpack(int index, const char *src)
{
    int k; memcpy(&k, src, sizeof(int));
    if(index >= 0 && index < (int)g_level_slot_stride.size()) {
        g_level_slot_stride[index] = k;
        g_level_host_ghosts_dirty.store(1, std::memory_order_relaxed);
    }
}

/* Collective: send one record to the ghosts. Returns 0 if the pool had to be re-imported (whole cells: the
   transport steps travel with them; the strides do not). */
static int transport_level_ghost_send(const struct ghost_compact_record *rec)
{
    if(NTask == 1) {return 1;}
    if(ghost_corridor_plan_is_valid() && ghost_corridor_plan_run(rec, GHOST_CORRIDOR_ALL_GAS)) {return 1;}
    if(rec->prepare_host_pack) {
        /* The compact fallback can use GPU-direct once its host fallback
         * is safe. The generic exchange otherwise treats this as host-only. */
        rec->prepare_host_pack();
        struct ghost_compact_record ready = *rec;
        ready.prepare_host_pack = nullptr;
        if(ghost_refresh_values_compact(&ready) == GHOST_REFRESH_OK) {return 1;}
    } else if(ghost_refresh_values_compact(rec) == GHOST_REFRESH_OK) {
        return 1;
    }
    transport_substep_rebuild_topology();
    return 0;
}

/* The per-slot strides cover every local and ghost slot (the pool may have been re-imported by a ghost send) */
static void transport_level_fit_slots(void)
{
    const int n_slots = IMAX(NumPart, ghost_get_num_local() + ghost_get_num_ghosts());
    if((int)g_level_slot_stride.size() < n_slots) {g_level_slot_stride.resize((size_t)n_slots, 0);}
}

/* The transport step of active gas cell i (step dt_i), from the values after the source injection that follows the timestep
   pass: the step recorded then, or, where none was recorded (it exceeded the cell's step, or the cell carried no CR /
   radiation energy then), the step the timestep pass would record from the values now (same formulas and conditions). */
static double transport_level_own_step(int i, double dt_i)
{
    double tdt = CellP[i].Transport_Dt_Subcycle;
    if(tdt > 0 && tdt < dt_i) {return tdt;}
    double L_particle = P[i].Get_Particle_Size(), tdt_now = MAX_REAL_NUMBER;
#if defined(COSMIC_RAY_FLUID) && !defined(SUPER_TIMESTEP_DIFFUSION)   /* with super-timestepping the timestep pass records no CR transport step */
    for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
        if(Get_Gas_CosmicRayPressure(i, k, CellP) > 1.0e-20 && CellP[i].CosmicRayEnergy[k] > 0) {tdt_now = DMIN(tdt_now, cosmic_ray_transport_dt(i, k, L_particle));}
    }
#endif
#ifdef RADTRANSFER
    double dt_courant = gas_courant_dt(i, L_particle), dt_superstep = MAX_REAL_NUMBER;
    tdt_now = DMIN(tdt_now, radiation_transport_dt(i, dt_i, L_particle, 0.5 * CellP[i].MaxSignalVel, diffusion_timestep_prefactor(), &dt_courant, &dt_superstep));
#endif
    return tdt_now;
}

#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
static void transport_level_host_record_last_subcycle_work(const int *h_active, const int *h_stride, int stride_len,
                                                           int n_rows, int n_sub, int sentinel, int n_gas)
{
    if(n_rows <= 0 || n_sub <= 1 || !h_active || n_gas <= 0) {return;}
    particle_arena::wait_host_ready(particle_arena::fields(particle_arena::FG_TIMEBIN), "tsub_last_subcycle_work_host");
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows))
#endif
    for(int aa = 0; aa < n_rows; aa++) {
        const int i = h_active[aa];
        if(i < 0 || i >= n_gas) {continue;}
        int obs = n_sub - 1;
        if(h_stride) {
            if(i >= stride_len) {continue;}
            const int ks = h_stride[i];
            obs = (ks > 0 && ks < sentinel) ? ((n_sub + ks - 1) / ks - 1) : 0;
        }
        CellP[i].LastSubcycleWork = transport_subcycle_ema_update(CellP[i].LastSubcycleWork, obs);
    }
}
#endif

/* Collective. Per active cell: its transport step (own and neighbours'), the sub-steps it needs (at most N), its stride, the
   2:1 smoothing over the list, the rows sorted by stride, and the smallest stride on any rank. Work O(rows + their pairs + ghosts). */
static void transport_level_assign(void)
{
    const int tdt_precomputed = g_tsub_tdt_precomputed_in_restore;
    g_tsub_tdt_precomputed_in_restore = 0;
    const int prune_vote_deferred = g_tsub_prune_vote_deferred;
    const int prune_any_local = g_tsub_prune_any_active_local;
    const int prune_fail_local = g_tsub_prune_failed_local;
    g_tsub_prune_vote_deferred = 0;
    g_tsub_prune_any_active_local = 0;
    g_tsub_prune_failed_local = 0;
    transport_level_clear_strides();
    g_transport_rows.gpu_sorted = false;
    g_transport_rows.any_reordered = false;
    g_level_rows.n_classes = 0; g_level_round_step = 1;
    if(!gizmo_sym_any_active_global) {return;}   /* no active gas anywhere (the same on every rank) */
    const bool prune_local_abort = (prune_vote_deferred != 0)
        && (prune_fail_local != 0 || gizmo_controlled_stop_local_reason() != nullptr);
    const int n_rows = prune_local_abort ? 0 : gizmo_sym_num_active;
    const int64_t n_pairs = prune_local_abort ? 0 : gizmo_sym_neighbor_list.total_pairs;
    const double level_begin_start = my_second();
    bool keep_gpu_csr = !prune_local_abort && !hydro_substep_use_host_omp(n_rows, n_pairs, All.Transport_Subcycle_N);
    int gpu_levels = 0;
#ifdef COSMIC_RAY_FLUID
    // Small CR rounds consume host rows and host pair weights throughout. Avoid
    // building device levels and immediately exporting them to the host solver.
    if(keep_gpu_csr)
#endif
    if(!prune_local_abort) {
        gpu_levels = transport_level_gpu_begin(gizmo_sym_active_indices,
            gizmo_sym_csr_offsets(), gizmo_sym_neighbor_list.neighbors, n_rows, n_pairs,
            IMAX(NumPart, ghost_get_num_local() + ghost_get_num_ghosts()),
            &gizmo_sym_neighbor_list_device, tdt_precomputed);
    }
    std::vector<double> own_step, hydro_dt;
    const bool host_rows_ready = !prune_local_abort && (gpu_levels || transport_require_host_rows(TransportHostRows::LevelHost));
    if(!prune_local_abort && !gpu_levels && host_rows_ready) {
        /* Drain any pending async restore unpack or deferred second kick before host level
         * work or receive-only host tdt unpack can read P[]/CellP[] on the CPU. */
        gpu_finish_second_halfstep_kick();
        transport_subcycle_gpu_finish_setup();
        own_step.resize((size_t)n_rows);
        hydro_dt.resize((size_t)n_rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows))
#endif
        for(int aa = 0; aa < n_rows; aa++) {
            const int i = gizmo_sym_active_indices[aa];
            hydro_dt[aa] = get_particle_timestep_in_physical(i, P);
            if(tdt_precomputed) {
                own_step[aa] = CellP[i].Transport_Dt_Subcycle;
            } else {
                own_step[aa] = transport_level_own_step(i, hydro_dt[aa]);
                CellP[i].Transport_Dt_Subcycle = own_step[aa];
            }
        }
    }
    g_tsub_topo_diag.lvl_begin += timediff(level_begin_start, my_second());
    g_level_gpu_active_host = gpu_levels ? 1 : 0;
    if(NTask > 1 && !ghost_corridor_plan_is_valid()) {
        size_t plan_b = 64;
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
        const size_t grad_b = transport_gradient_ghost_record_bytes_ssot();
        if(grad_b > plan_b) {plan_b = grad_b;}
#endif
        (void)ghost_corridor_plan_build(plan_b);
    }
    static struct ghost_compact_record tdt_record = {
        transport_level_tdt_bytes(), transport_level_tdt_pack, transport_level_tdt_unpack,
        NULL, transport_subcycle_gpu_finish_setup,
#ifdef COSMIC_RAY_FLUID
        [](const int *slots, char *buf, int count, size_t bytes) -> int {
            if(!g_level_gpu_active_host) {return 0;}
            return transport_level_tdt_pack_device(slots, buf, count, bytes);
        },
        [](const int *slots, const char *buf, int count, size_t bytes, const int *host_slots, int cls) -> int {
            if(!g_level_gpu_active_host) {return 0;}
            return transport_level_tdt_unpack_device(slots, buf, count, bytes, host_slots, cls);
        }
#else
        transport_level_tdt_pack_device, transport_level_tdt_unpack_device
#endif
    };
    const double tdt_exchange_start = my_second();
    const int same_topology = tdt_precomputed ? 1 : transport_level_ghost_send(&tdt_record);
    g_tsub_topo_diag.tdt_exch += timediff(tdt_exchange_start, my_second());
    g_level_gpu_active_host = 0;
    std::vector<int> need;
    int need_max_local = 1;
    int need_min_local = INT_MAX;
    int need_failed = !host_rows_ready;
    if(gpu_levels && same_topology) {
        need_failed = !transport_level_gpu_needs(TRANSPORT_SUBCYCLE, &need_max_local, &need_min_local, tdt_precomputed);
    } else {
        transport_subcycle_gpu_finish_setup();
        if(gpu_levels) {
            /* Reimport replaced the CSR, while the original double-precision
             * own/hydro steps still belong to the same local rows. */
            own_step.resize((size_t)n_rows);
            hydro_dt.resize((size_t)n_rows);
            need_failed = !transport_level_gpu_copy_steps(hydro_dt.data(), own_step.data());
            transport_level_gpu_end(nullptr, 0);
            gpu_levels = 0;
        }
        if(n_rows > 0 && !gizmo_sym_ensure_host_csr()) {need_failed = 1;}
        need.resize((size_t)n_rows);
        const int64_t *offsets = gizmo_sym_csr_offsets();
        const int *neighbors = gizmo_sym_neighbor_list.neighbors;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max:need_max_local) reduction(min:need_min_local) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows))
#endif
        for(int aa = 0; aa < n_rows; aa++) {
            if(need_failed) {continue;}
            double tdt = own_step[aa];
            for(int64_t q = offsets[aa]; q < offsets[aa + 1]; q++) {
                const int j = neighbors[q];
                if(P[j].Type == 0 && CellP[j].Transport_Dt_Subcycle > 0) {
                    tdt = DMIN(tdt, CellP[j].Transport_Dt_Subcycle);
                }
            }
            need[aa] = transport_subcycle_need(hydro_dt[aa], tdt, TRANSPORT_SUBCYCLE);
            if(need[aa] > need_max_local) {need_max_local = need[aa];}
            if(need[aa] < need_min_local) {need_min_local = need[aa];}
        }
    }
    int touched_oom = 0;
    try {g_level_touched_rows.resize((size_t)n_rows);}
    catch(const std::bad_alloc &) {touched_oom = 1;}
    /* When All.Transport_Subcycle_N <= 1, complete setup finish & local drains BEFORE
     * the collective reduction so that when n_sub <= 1 and every rank defers one-round
     * host rows, zero failing operations occur before transport_subcycle_setup_poll()
     * and the skip is strictly rank-uniform across all ranks. On n_sub > 1 steps, keep
     * setup finish overlapped after the Allreduce. */
    if(All.Transport_Subcycle_N <= 1) {
        transport_subcycle_gpu_finish_setup();
        gizmo_stop_poll_local_drains();
    }
    const bool can_defer_one_round_host_rows = (keep_gpu_csr && gizmo_gpu_is_host_backend() == 0
        && gizmo_particle_storage_device_reads_in_place()
        && (n_rows == 0
            || (g_transport_rows.reserved
                && transport_row_lease_matches(gizmo_sym_neighbor_list_device, g_transport_rows.order))));
    int need_in[7] = {
        need_max_local,
        (need_failed || gizmo_controlled_stop_local_reason() != nullptr) ? 1 : 0,
        touched_oom,
        (n_rows > 0 && need_min_local > 0 && need_min_local < INT_MAX) ? -need_min_local : INT_MIN,
        can_defer_one_round_host_rows ? 0 : 1,
        prune_vote_deferred ? prune_any_local : 0,
        prune_vote_deferred ? (prune_fail_local || gizmo_controlled_stop_local_reason() != nullptr ? 1 : 0) : 0
    };
    int need_out[7] = {1, 0, 0, INT_MIN, 0, 0, 0};
    MPI_Allreduce(need_in, need_out, 7, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(prune_vote_deferred) {
        /* P1-3: publish global active flag and execute prune-failed cleanup BEFORE any early return. */
        gizmo_sym_any_active_global = need_out[5];
        if(need_out[6]) {
            g_tsub_reuse_diag.prune_failed++;
            g_substep_ghosts_compact_only = 0;
            g_level_touched_rows.clear();
            transport_level_gpu_end(nullptr, 0);
            ghost_exchange_cleanup();
            transport_release_symmetric_list();
            gizmo_request_controlled_stop(7724, "Transport CSR eligibility pruning failed", __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        if(!gizmo_sym_any_active_global) {
            g_tsub_reuse_diag.ok++;
            g_level_touched_rows.clear();
            transport_level_gpu_end(nullptr, 0);
            return;
        }
        g_tsub_reuse_diag.ok++;
    }
    if(need_out[1]) {
        g_level_touched_rows.clear();
        transport_level_gpu_end(nullptr, 0);
        return;
    }
    const int need_max = need_out[0];
    const int need_min_global = (need_out[3] > INT_MIN) ? -need_out[3] : need_max;
    if(need_max > All.Transport_Subcycle_N) {
        if(ThisTask == 0) {printf("Transport subcycling: %d sub-steps (raised from %d by a cell's need after source injection)\n", need_max, All.Transport_Subcycle_N);}
        All.Transport_Subcycle_N = need_max; All.Transport_Subcycle_dt_fraction = 1.0 / (double)need_max;
    }
    const int n_sub = All.Transport_Subcycle_N;
    if(n_sub <= 1 || need_out[2]) {
        g_level_touched_rows.clear();
        /* W62/W66A one-round residency: keep immutable native device CSR rows resident
         * without eager D2H when the single round runs on the device; any host fallback
         * consumer acquires host IDs lazily once before reading them. */
        const bool defer_one_round_host_rows = (n_sub <= 1 && !need_out[2] && can_defer_one_round_host_rows);
        if(!defer_one_round_host_rows) {
            (void)transport_require_host_rows(TransportHostRows::LevelHost);
        }
        if(n_sub > 1 && need_out[2]) {
            if(gpu_levels) {
                transport_level_gpu_record_last_subcycle_work(n_sub, n_sub, N_gas, /*uniform_all=*/true);
            } else {
                transport_level_host_record_last_subcycle_work(gizmo_sym_active_indices, nullptr, 0, n_rows, n_sub, n_sub, N_gas);
            }
        }
        transport_level_gpu_end(keep_gpu_csr ? (transport_device_csr_neighbors() ? transport_device_csr_neighbors() : gizmo_sym_neighbor_list.neighbors) : nullptr, n_pairs);
        if(n_sub <= 1 && need_out[1] == 0 && need_out[2] == 0 && need_out[4] == 0) {
            /* Strictly rank-uniform: setup_finish, local drains, and stop vote completed
             * cleanly before the Allreduce and no rank touched host rows or stride_pending. */
            g_tsub_setup_stop_polled = 1;
        }
        if(need_out[2] && n_sub > 1 && ThisTask == 0) {
            printf("Transport sub-step levels: touched-row scratch OOM; every cell takes every sub-step this step\n");
        }
        return;
    }
    transport_level_fit_slots();
    int sentinel = 1, n_classes = 1; while(sentinel < n_sub && n_classes < TRANSPORT_LEVEL_MAX_CLASSES) {sentinel <<= 1; n_classes++;}   /* a cell needing one update takes it at s = 0 only */
    bool touched_rows_ready = n_rows == 0;
    if(n_rows > 0 && gizmo_sym_active_indices) {
        std::copy_n(gizmo_sym_active_indices, n_rows, g_level_touched_rows.data());
        touched_rows_ready = true;
    }
    auto stride_from_need = [sentinel, n_sub](int nd) -> int {
        int s = sentinel;
        if(nd > 1) {s = 1; while(2LL * s * nd <= n_sub) {s <<= 1;}}
        return s;
    };
    const int uniform_stride_val = stride_from_need(need_max);
    const bool globally_uniform_stride = (uniform_stride_val == stride_from_need(need_min_global));
    /* Strictly rank-uniform: when every active gas cell globally shares uniform_stride_val
     * and the corridor is not an all-gas MG step, every imported ghost already carries
     * fresh Type/Mass/TimeBin matching its owner, so ghost strides can be populated locally
     * with zero P2P exchange. */
    const bool uniform_local_ghosts = globally_uniform_stride
        && !gizmo_hydro_corridor_mg_needs_all_gas() && NTask > 1 && (TIMEBINS <= 64);
    uint64_t active_bin_mask = 0ULL;
    if(uniform_local_ghosts) {
        for(int b = 0; b < TIMEBINS && b < 64; ++b) {
            if(TimeBinActive[b]) {active_bin_mask |= (1ULL << b);}
        }
    }
    g_level_ghost_begin = ghost_get_num_local();
    g_level_ghost_end = g_level_ghost_begin + ghost_get_num_ghosts();
    g_level_gpu_active_host = gpu_levels ? 1 : 0;
    g_level_host_ghosts_dirty.store(0, std::memory_order_relaxed);
    if(gpu_levels) {
        if(!transport_level_gpu_init_strides(n_sub, sentinel, n_classes - 1,
                                             globally_uniform_stride ? 1 : 0,
                                             uniform_local_ghosts ? uniform_stride_val : 0,
                                             active_bin_mask)) {
            int fb_ok = 1;
            try {need.resize((size_t)n_rows);}
            catch(const std::bad_alloc &) {fb_ok = 0; need.clear();}
            if(fb_ok && n_rows > 0 && !transport_level_gpu_copy_needs(need.data())) {fb_ok = 0;}
            if(fb_ok && n_rows > 0 && !gizmo_sym_ensure_host_csr()) {fb_ok = 0;}
            if(fb_ok && !transport_require_host_rows(TransportHostRows::LevelHost)) {fb_ok = 0;}
            if(fb_ok && !touched_rows_ready) {
                std::copy_n(gizmo_sym_active_indices, n_rows, g_level_touched_rows.data());
                touched_rows_ready = true;
            }
            transport_level_gpu_end(nullptr, 0);
            gpu_levels = 0;
            g_level_gpu_active_host = 0;
            if(!fb_ok && gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(7716, "transport level lazy stride fallback failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
        }
    }
    if(!gpu_levels && !gizmo_controlled_stop_local_reason()) {
        g_level_host_strides_populated = 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows))
#endif
        for(int aa = 0; aa < n_rows; aa++) {
            const int nd = (aa < (int)need.size()) ? need[aa] : n_sub;
            int stride = sentinel;
            if(nd > 1) {stride = 1; while(2LL * stride * nd <= n_sub) {stride <<= 1;}}
            g_level_slot_stride[gizmo_sym_active_indices[aa]] = stride;
        }
        if(uniform_local_ghosts && g_level_ghost_end > g_level_ghost_begin) {
            particle_arena::wait_host_ready(
                particle_arena::fields(particle_arena::FG_GEOM)
                | particle_arena::fields(particle_arena::FG_TIMEBIN),
                "tsub_uniform_ghost_strides");
            const int g_begin = g_level_ghost_begin;
            const int g_end = std::min(g_level_ghost_end, std::min((int)g_level_slot_stride.size(), NumPart));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, g_end - g_begin))
#endif
            for(int s = g_begin; s < g_end; ++s) {
                const int tb = P[s].TimeBin;
                const bool act = (P[s].Type == 0 && P[s].Mass > 0 && tb >= 0 && tb < TIMEBINS
                                  && (((active_bin_mask >> tb) & 1ULL) != 0ULL));
                g_level_slot_stride[s] = act ? uniform_stride_val : 0;
            }
        }
    }

    /* 2:1 smoothing: a row's stride at most twice the smallest stride among its active neighbours, to convergence.
       Because the 2:1 contraction is monotone decreasing on powers of two, converging locally via race-free Jacobi
       sweeps before each MPI ghost round reaches the exact same unique greatest fixed point in fewer MPI rounds.
       When gpu_levels is active, stride_record packs/unpacks directly from g_substep_level_stride on GPU (with
       prepare_host_pack exporting lazily only on host fallback), eliminating per-pass D2H/H2D round trips. */
    static struct ghost_compact_record stride_record = {
        sizeof(int), transport_level_stride_pack, transport_level_stride_unpack,
        NULL, transport_level_stride_prepare_host_pack,
        transport_level_stride_pack_device, transport_level_stride_unpack_device
    };
    int strides_ok = uniform_local_ghosts ? 1 : transport_level_ghost_send(&stride_record), converged = 0;
    bool fused_min_done = false;
    bool uniform_host_sched = false;
    TransportLevelScheduleSummary dev_sched = {};
    int fused_min_out[2 + TRANSPORT_LEVEL_MAX_CLASSES] = {};
    if(globally_uniform_stride && strides_ok) {
        /* Every active cell on every rank shares the exact same initial stride (and inactive
         * neighbors carry stride 0), so 2:1 smoothing is an exact mathematical no-op.
         * Populate dev_sched directly on host in O(1) without launching a GPU reduction/fence. */
        converged = 1;
        if(gpu_levels && n_classes > 0 && n_classes <= TRANSPORT_LEVEL_MAX_CLASSES) {
            for(int c = 0; c < TRANSPORT_LEVEL_MAX_CLASSES; ++c) {dev_sched.class_counts[c] = 0;}
            dev_sched.is_unsorted = 0;
            if(n_rows > 0) {
                dev_sched.k_min_local = (uniform_stride_val < sentinel) ? uniform_stride_val : sentinel;
                int cls = 0;
                for(int s = uniform_stride_val; s > 1 && cls + 1 < n_classes; s >>= 1) {++cls;}
                dev_sched.class_counts[cls] = n_rows;
            } else {
                dev_sched.k_min_local = sentinel;
            }
            uniform_host_sched = true;
        }
    } else {
    int *next_stride = (!gpu_levels && n_rows > 0) ? (int *)malloc((size_t)n_rows * sizeof(int)) : NULL;
    for(int pass = 0; pass < 32 && strides_ok; pass++) {
        g_tsub_diag_topo_smooth_rounds++;
        int changed = 0;
        int fused_sched_valid = 0;
        const int stride_len = (int)g_level_slot_stride.size();
        const int *stride_ro = g_level_slot_stride.data();
        int *stride_rw = g_level_slot_stride.data();
        const int *act_p = gizmo_sym_active_indices;
        const int64_t *off_p = gizmo_sym_csr_offsets();
        const int *ngb_p = gizmo_sym_neighbor_list.neighbors;
        if(gpu_levels) {
            const bool import_host_gh = (g_level_host_ghosts_dirty.exchange(0, std::memory_order_relaxed) != 0);
            const double smooth_gpu_start = my_second();
            (void)transport_level_gpu_smooth(stride_rw, nullptr, &changed, import_host_gh, /*export_host_sends=*/false,
                                             n_classes, sentinel, &dev_sched, &fused_sched_valid);
            g_tsub_topo_diag.smooth_gpu += timediff(smooth_gpu_start, my_second());
        } else if(gizmo_controlled_stop_local_reason() != NULL || (n_rows > 0 && !ngb_p)) {
            /* Deferred fallback stop: skip host CSR dereference and let smooth_in[1] drain collectively. */
        } else if(next_stride != NULL) {
            for(int local_iter = 0; local_iter < 32; local_iter++) {
                int local_changed = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:local_changed) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows))
#endif
                for(int aa = 0; aa < n_rows; aa++) {
                    const int i = act_p[aa];
                    const int cur = stride_ro[i];
                    int stride = cur;
                    for(int64_t q = off_p[aa]; q < off_p[aa + 1]; q++) {
                        const int j = ngb_p[q];
                        const int k_j = (j >= 0 && j < stride_len) ? stride_ro[j] : 0;
                        if(k_j > 0 && stride > 2LL * k_j) {stride = 2 * k_j;}
                    }
                    next_stride[aa] = stride;
                    if(stride != cur) {local_changed |= 1;}
                }
                if(!local_changed) {break;}
                changed = 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows))
#endif
                for(int aa = 0; aa < n_rows; aa++) {stride_rw[act_p[aa]] = next_stride[aa];}
            }
        } else {
            for(int local_iter = 0; local_iter < 32; local_iter++) {
                int local_changed = 0;
                for(int aa = 0; aa < n_rows; aa++) {
                    const int i = act_p[aa];
                    int stride = stride_rw[i];
                    for(int64_t q = off_p[aa]; q < off_p[aa + 1]; q++) {
                        const int j = ngb_p[q];
                        const int k_j = (j >= 0 && j < stride_len) ? stride_rw[j] : 0;
                        if(k_j > 0 && stride > 2LL * k_j) {stride = 2 * k_j;}
                    }
                    if(stride != stride_rw[i]) {stride_rw[i] = stride; local_changed = 1;}
                }
                if(!local_changed) {break;}
                changed = 1;
            }
        }
        const double smooth_mpi_start = my_second();
        const int local_stop = (gizmo_controlled_stop_local_reason() != nullptr) ? 1 : 0;
        const bool can_fuse =
#if defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && !defined(TRANSPORT_GRADIENTS_DIRECT_FASTPATH)
            false;
#else
            (!local_stop && !changed && (n_rows == 0 || (gpu_levels && fused_sched_valid)));
#endif
        int smooth_in[5 + TRANSPORT_LEVEL_MAX_CLASSES];
        int smooth_out[5 + TRANSPORT_LEVEL_MAX_CLASSES];
        smooth_in[0] = changed;
        smooth_in[1] = local_stop;
        smooth_in[2] = -sentinel;
        smooth_in[3] = 0;
        smooth_in[4] = can_fuse ? 0 : 1;
        for(int c = 0; c < n_classes; ++c) {smooth_in[5 + c] = 0;}
        if(can_fuse) {
            int kmin_cand = sentinel;
            int sort_ok_cand = 1;
            int cand_counts[TRANSPORT_LEVEL_MAX_CLASSES] = {0};
            if(n_rows > 0) {
                kmin_cand = dev_sched.k_min_local;
                unsigned int cmask = 0;
                for(int c = 0; c < n_classes; ++c) {
                    cand_counts[c] = dev_sched.class_counts[c];
                    if(cand_counts[c] > 0) {cmask |= 1u << c;}
                }
                if((cmask & (cmask - 1u)) != 0u && dev_sched.is_unsorted != 0) {
                    const bool sort_device_only = gpu_levels && keep_gpu_csr && !gizmo_sym_active_indices;
                    if(!sort_device_only) {
                        try {
                            g_level_row_order.resize((size_t)n_rows);
                            g_level_old_offsets.resize((size_t)n_rows + 1);
                            g_transport_pair_starts.resize((size_t)n_rows);
                        } catch(const std::bad_alloc &) {sort_ok_cand = 0;}
                    }
                }
            }
            smooth_in[2] = -kmin_cand;
            smooth_in[3] = -(sort_ok_cand ? 1 : 0);
            int cum = 0;
            for(int c = 0; c < n_classes; ++c) {
                cum += cand_counts[c];
                const bool overlap = cum >= TSUB_OVERLAP_MIN_ROWS_PER_RANK
                    || transport_substep_resident_work(cum, All.Transport_Subcycle_N);
                smooth_in[5 + c] = overlap ? 1 : 0;
            }
        }
        MPI_Allreduce(smooth_in, smooth_out, 5 + n_classes, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(smooth_out[1]) {
            free(next_stride);
            g_level_gpu_active_host = 0;
            transport_level_gpu_end(nullptr, 0);
            if(!gizmo_sym_active_indices) {g_level_touched_rows.clear();}
            transport_level_clear_strides();
            return;
        }
        if(!smooth_out[0]) {
            converged = 1;
            if(smooth_out[4] == 0) {
                fused_min_done = true;
                fused_min_out[0] = -smooth_out[2];
                fused_min_out[1] = -smooth_out[3];
                for(int c = 0; c < n_classes; ++c) {fused_min_out[2 + c] = smooth_out[5 + c] ? -1 : 0;}
            }
            g_tsub_topo_diag.smooth_mpi += timediff(smooth_mpi_start, my_second());
            break;
        }
        strides_ok = transport_level_ghost_send(&stride_record);
        transport_level_fit_slots();
        g_tsub_topo_diag.smooth_mpi += timediff(smooth_mpi_start, my_second());
    }
    free(next_stride);
    }
    int stride_download_ok = 1;
    const bool ghosts_already_on_host = (g_level_host_ghosts_dirty.exchange(0, std::memory_order_relaxed) != 0);
    bool device_schedule_only = false;
    if(fused_min_done) {
        if(gpu_levels) {
            device_schedule_only = true;
            g_level_host_strides_populated = 0;
            g_level_touched_rows.clear();
            g_level_ghost_begin = g_level_ghost_end = 0;
        } else {
            g_level_touched_rows.clear();
        }
    } else if(gpu_levels && strides_ok && converged && !ghosts_already_on_host) {
        stride_download_ok = uniform_host_sched
            ? 1 : transport_level_gpu_summarize_schedule(n_classes, sentinel, &dev_sched);
        if(stride_download_ok) {
            device_schedule_only = true;
            g_level_host_strides_populated = 0;
            g_level_touched_rows.clear();
            g_level_ghost_begin = g_level_ghost_end = 0;
        }
    } else if(gpu_levels && strides_ok && converged) {
        const bool deferred = gizmo_sym_num_active > 0 && !gizmo_sym_active_indices;
        int *reserve = deferred ? transport_host_row_reserve() : nullptr;
        stride_download_ok = (!deferred || reserve) &&
            transport_level_gpu_export_strides(gizmo_sym_active_indices, g_level_slot_stride.data(),
                                              true, !ghosts_already_on_host, reserve);
        if(stride_download_ok && reserve) {transport_publish_host_rows(TransportHostRows::LevelSchedule);}
        if(stride_download_ok) {g_level_host_strides_populated = 1;}
    } else if(!gizmo_controlled_stop_local_reason()) {
        stride_download_ok = transport_require_host_rows(TransportHostRows::LevelHost);
        if(stride_download_ok) {g_level_host_strides_populated = 1;}
    } else {
        stride_download_ok = 0;
    }
    if(!device_schedule_only && !touched_rows_ready && gizmo_sym_active_indices) {
        std::copy_n(gizmo_sym_active_indices, gizmo_sym_num_active, g_level_touched_rows.data());
    }
    g_level_gpu_active_host = 0;
    int sort_alloc_ok = stride_download_ok;
    int k_min_local = sentinel;
    const int n_rows_now = gizmo_sym_num_active;
    int *gradient_neighbors = nullptr;
    int class_counts[TRANSPORT_LEVEL_MAX_CLASSES] = {0};
    unsigned int class_mask = 0;
    bool rows_sorted = true;
    auto materialize_host_strides_from_gpu = [&]() -> bool {
        if(g_level_host_strides_populated) {return true;}
        if(n_rows_now > 0 && !gizmo_sym_active_indices
           && !transport_require_host_rows(TransportHostRows::LevelSchedule)) {
            return false;
        }
        transport_level_fit_slots();
        g_level_ghost_begin = ghost_get_num_local();
        g_level_ghost_end = g_level_ghost_begin + ghost_get_num_ghosts();
        if(!transport_level_gpu_export_strides(gizmo_sym_active_indices, g_level_slot_stride.data(),
                                               true, !ghosts_already_on_host, nullptr)) {
            return false;
        }
        try {
            g_level_touched_rows.resize((size_t)n_rows_now);
            if(n_rows_now > 0 && gizmo_sym_active_indices) {
                std::copy_n(gizmo_sym_active_indices, n_rows_now, g_level_touched_rows.data());
            }
        } catch(const std::bad_alloc &) {
            g_level_host_sends_dirty = 1;
            return false;
        }
        g_level_host_strides_populated = 1;
        return true;
    };
    if(strides_ok && converged && stride_download_ok) {
        if(device_schedule_only) {
            k_min_local = dev_sched.k_min_local;
            for(int c = 0; c < n_classes; ++c) {
                class_counts[c] = dev_sched.class_counts[c];
                if(class_counts[c] > 0) {class_mask |= 1u << c;}
            }
            rows_sorted = (dev_sched.is_unsorted == 0);
        } else if(!fused_min_done) {
#ifdef _OPENMP
        if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n_rows_now)) {
#pragma omp parallel
            {
                int k_min_t = sentinel;
                unsigned int mask_t = 0;
                int lc[TRANSPORT_LEVEL_MAX_CLASSES] = {0};
#pragma omp for schedule(static) nowait
                for(int aa = 0; aa < n_rows_now; aa++) {
                    const int ks = g_level_slot_stride[gizmo_sym_active_indices[aa]];
                    if(ks < k_min_t) {k_min_t = ks;}
                    int c = transport_level_floor_log2(ks);
                    if(c >= n_classes) {c = n_classes - 1;}
                    mask_t |= 1u << c;
                    lc[c]++;
                }
#pragma omp critical
                {
                    if(k_min_t < k_min_local) {k_min_local = k_min_t;}
                    class_mask |= mask_t;
                    for(int c = 0; c < n_classes; c++) {class_counts[c] += lc[c];}
                }
            }
        } else
#endif
        {
            for(int aa = 0; aa < n_rows_now; aa++) {
                const int ks = g_level_slot_stride[gizmo_sym_active_indices[aa]];
                if(ks < k_min_local) {k_min_local = ks;}
                int c = transport_level_floor_log2(ks);
                if(c >= n_classes) {c = n_classes - 1;}
                class_mask |= 1u << c;
                class_counts[c]++;
            }
        }
        rows_sorted = transport_level_rows_already_sorted(n_rows_now);
        }
        if(!fused_min_done && (class_mask & (class_mask - 1u)) != 0u && !rows_sorted) {
#if defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && !defined(TRANSPORT_GRADIENTS_DIRECT_FASTPATH)
            /* The external gradient consumer still accepts a contiguous CSR. */
            keep_gpu_csr = false;
            if(device_schedule_only && !materialize_host_strides_from_gpu()) {sort_alloc_ok = 0;}
            try {
                g_level_row_order.resize((size_t)n_rows_now);
                g_level_old_offsets.resize((size_t)n_rows_now + 1);
                const size_t n_pairs = (size_t)gizmo_sym_neighbor_list.total_pairs;
                if(n_pairs > 0) {
                    if(n_pairs <= g_level_gradient_neighbors_cap) {
                        gradient_neighbors = g_level_gradient_neighbors;
                    } else {
                        const size_t bytes = n_pairs * sizeof(int);
                        gradient_neighbors = (int *)malloc(bytes);
                        if(gradient_neighbors && bytes <= GIZMO_LEVEL_SORT_RETAIN_CAP_BYTES) {
                            free(g_level_gradient_neighbors);
                            g_level_gradient_neighbors = gradient_neighbors;
                            g_level_gradient_neighbors_cap = n_pairs;
                        }
                    }
                    sort_alloc_ok = sort_alloc_ok && (gradient_neighbors != nullptr && gizmo_sym_ensure_host_csr());
                }
            } catch(const std::bad_alloc &) {sort_alloc_ok = 0;}
#else
            const bool sort_device_only = device_schedule_only && gpu_levels && keep_gpu_csr && !gizmo_sym_active_indices;
            if(!sort_device_only) {
                try {
                    g_level_row_order.resize((size_t)n_rows_now);
                    g_level_old_offsets.resize((size_t)n_rows_now + 1);
                    g_transport_pair_starts.resize((size_t)n_rows_now);
                } catch(const std::bad_alloc &) {sort_alloc_ok = 0;}
            }
#endif
        }
    }
    /* Piggyback per-class overlap eligibility and uniform corridor-alias readiness onto the
     * existing MPI_MIN collective so the alias vs. build_device branch is strictly rank-uniform
     * with zero extra collectives (P1-2). */
    int min_out[3 + TRANSPORT_LEVEL_MAX_CLASSES];
    int all_corridor_alias_ok = 0;
    if(fused_min_done) {
        for(int c = 0; c < 2 + n_classes; ++c) {min_out[c] = fused_min_out[c];}
        min_out[2 + n_classes] = 0;
    } else {
        int alias_local_ok = 0;
        if(globally_uniform_stride && !gizmo_hydro_corridor_mg_needs_all_gas()
           && NTask > 1 && g_tsub_inactive_grads_certified) {
            size_t alias_rb = transport_substep_ghost_record_bytes();
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
            const size_t alias_grad_rb = transport_gradient_ghost_record_bytes();
            if(alias_grad_rb > alias_rb) {alias_rb = alias_grad_rb;}
#endif
            alias_local_ok = (alias_rb > 0) ? ghost_corridor_plan_alias_ready(alias_rb) : 0;
        }
        int min_in[3 + TRANSPORT_LEVEL_MAX_CLASSES];
        min_in[0] = k_min_local;
        min_in[1] = gizmo_controlled_stop_local_reason() ? -1 : sort_alloc_ok;
        {
            int cum = 0;
            for(int c = 0; c < n_classes; c++) {
                cum += class_counts[c];
                const bool overlap = cum >= TSUB_OVERLAP_MIN_ROWS_PER_RANK
                    || transport_substep_resident_work(cum, All.Transport_Subcycle_N);
                min_in[2 + c] = overlap ? -1 : 0;
            }
        }
        min_in[2 + n_classes] = alias_local_ok;
        min_out[0] = sentinel;
        min_out[1] = 1;
        for(int c = 0; c < n_classes; c++) {min_out[2 + c] = 0;}
        min_out[2 + n_classes] = 0;
        MPI_Allreduce(min_in, min_out, 3 + n_classes, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        all_corridor_alias_ok = min_out[2 + n_classes];
    }
    const int all_sort_ok = min_out[1];
    if(all_sort_ok < 0) {
        transport_level_gpu_end(nullptr, 0);
        if(!gizmo_sym_active_indices) {g_level_touched_rows.clear();}
        transport_level_clear_strides();
        return;
    }
    if(!strides_ok || !converged || !all_sort_ok) {   /* pool re-imported, no convergence, or sort OOM (agreed globally): every cell updates on every sub-step */
        if(n_rows_now > 0 && !gizmo_sym_active_indices) {(void)transport_require_host_rows(TransportHostRows::LevelHost);}
        if(n_rows_now > 0 && gizmo_sym_active_indices) {
            transport_level_fit_slots();
            g_level_host_strides_populated = 1;
            try {
                g_level_touched_rows.resize((size_t)n_rows_now);
                std::copy_n(gizmo_sym_active_indices, n_rows_now, g_level_touched_rows.data());
            } catch(const std::bad_alloc &) {g_level_host_sends_dirty = 1;}
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows_now))
#endif
            for(int aa = 0; aa < n_rows_now; aa++) {g_level_slot_stride[gizmo_sym_active_indices[aa]] = 1;}
        }
        if(gpu_levels) {
            transport_level_gpu_record_last_subcycle_work(n_sub, sentinel, N_gas, /*uniform_all=*/true);
        } else {
            transport_level_host_record_last_subcycle_work(gizmo_sym_active_indices, nullptr, 0, n_rows_now, n_sub, sentinel, N_gas);
        }
        n_classes = 1;
        g_level_round_step = 1;
        if(ThisTask == 0) {
            printf("Transport sub-step levels: %s; every cell takes every sub-step this step\n",
                   !strides_ok ? "ghost pool re-imported" : (!converged ? "smoothing did not converge" : "row-sort scratch OOM"));
        }
        g_transport_pair_starts.clear();
        (void)transport_level_sort_rows(1, nullptr, nullptr, nullptr, nullptr);
        transport_level_clear_strides();
    } else {
        if(gpu_levels) {
            transport_level_gpu_record_last_subcycle_work(n_sub, sentinel, N_gas);
        } else {
            transport_level_host_record_last_subcycle_work(gizmo_sym_active_indices, g_level_slot_stride.data(),
                                                           (int)g_level_slot_stride.size(),
                                                           n_rows_now, n_sub, sentinel, N_gas);
        }
        g_level_round_step = min_out[0];
        transport_level_set_row_ends(n_classes, class_counts);
        g_level_class_pair_end_valid = false;
        const double sort_start = my_second();
        if((class_mask & (class_mask - 1u)) != 0u && !rows_sorted) {
            g_transport_rows.any_reordered = true;
            const bool sort_device_only = device_schedule_only && gpu_levels && keep_gpu_csr && !gizmo_sym_active_indices;
            bool sorted_device = false;
            if(sort_device_only) {
                sorted_device = transport_level_gpu_sort_rows(class_counts, n_classes, nullptr, nullptr, nullptr,
                                                              g_level_class_pair_end);
                if(sorted_device) {
                    g_level_class_pair_end_valid = true;
                    g_transport_rows.device_rows = transport_level_gpu_sorted_active();
                    g_transport_rows.sorted_on_device = true;
                    g_transport_rows.gpu_sorted = true;
                }
            } else if(gpu_levels && keep_gpu_csr && !g_transport_pair_starts.empty()) {
                sorted_device = transport_level_gpu_sort_rows(class_counts, n_classes, gizmo_sym_active_indices,
                                                              gizmo_sym_csr_offsets(), g_transport_pair_starts.data(),
                                                              g_level_class_pair_end);
                if(sorted_device) {
                    g_level_class_pair_end_valid = true;
                    g_transport_rows.gpu_sorted = true;
                }
            }
            if(!sorted_device) {
                bool fb_ready = materialize_host_strides_from_gpu();
                if(fb_ready) {
                    try {
                        g_level_row_order.resize((size_t)n_rows_now);
                        g_level_old_offsets.resize((size_t)n_rows_now + 1);
                        if(!gradient_neighbors) {g_transport_pair_starts.resize((size_t)n_rows_now);}
                    } catch(const std::bad_alloc &) {fb_ready = false;}
                }
                if(fb_ready) {
                    (void)transport_level_sort_rows(n_classes, g_level_row_order.data(),
                                                    g_level_touched_rows.data(), g_level_old_offsets.data(),
                                                    gradient_neighbors);
                } else {
                    gizmo_request_controlled_stop(7716, "transport level host row-sort fallback failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
            }
        } else {
            g_transport_pair_starts.clear();
            g_tsub_topo_diag.single_cls++;
            if(device_schedule_only) {
                if(n_classes == 1 || n_rows_now == 0) {
                    for(int c = 0; c < n_classes; ++c) {g_level_class_pair_end[c] = (n_rows_now > 0) ? n_pairs : 0;}
                    g_level_class_pair_end_valid = true;
                } else if(transport_level_gpu_copy_class_pair_ends(g_level_rows.row_end, n_classes, g_level_class_pair_end)) {
                    g_level_class_pair_end_valid = true;
                }
            }
        }
        g_tsub_topo_diag.sort_rows += timediff(sort_start, my_second());
        unsigned int ov_mask = 0u;
        for(int c = 0; c < n_classes; c++) {
            if(min_out[2 + c] < 0) {ov_mask |= (1u << c);}
        }
        g_level_overlap_class_mask = ov_mask;
        g_level_ghost_strides_valid = 1;
        g_level_ghost_epoch = ghost_provenance_epoch();
        g_level_host_strides_uniform = 0;
        if(NTask > 1) {
            size_t max_rb = transport_substep_ghost_record_bytes();
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
            const size_t grad_rb = transport_gradient_ghost_record_bytes();
            if(grad_rb > max_rb) {max_rb = grad_rb;}
#endif
            if(max_rb > 0) {
                const double plan_start = my_second();
                const uint64_t *d_tagged = nullptr;
                uint32_t stamp_gen = 0;
                int stride_span = 0;
                if(gpu_levels && !ghosts_already_on_host) {
                    (void)transport_level_gpu_tagged_strides(&d_tagged, &stamp_gen, &stride_span);
                }
                const int *h_strides = g_level_host_strides_populated ? g_level_slot_stride.data() : nullptr;
                const int h_strides_len = g_level_host_strides_populated ? (int)g_level_slot_stride.size() : 0;
                int dev_plan_rc = 0;
                if(all_corridor_alias_ok) {
                    int uniform_cls = 0;
                    for(int s = uniform_stride_val; s > 1 && uniform_cls + 1 < n_classes; s >>= 1) {++uniform_cls;}
                    dev_plan_rc = ghost_refresh_stride_plan_alias_corridor(uniform_cls, n_classes, max_rb);
                } else {
                    dev_plan_rc = ghost_refresh_stride_plan_build_device(
                        d_tagged, stamp_gen, stride_span, n_classes, max_rb, h_strides, h_strides_len);
                }
                if(dev_plan_rc <= 0) {
                    int host_mat_ok = 1;
                    if(gpu_levels && !g_level_host_strides_populated) {
                        host_mat_ok = materialize_host_strides_from_gpu() ? 1 : 0;
                    }
                    int all_host_mat_ok = 0;
                    MPI_Allreduce(&host_mat_ok, &all_host_mat_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
                    g_level_host_strides_uniform = all_host_mat_ok ? 1 : 0;
                    if(all_host_mat_ok
                       && ghost_refresh_stride_plan_build(g_level_slot_stride.data(), (int)g_level_slot_stride.size(),
                                                          n_classes, max_rb)) {
#ifdef COSMIC_RAY_FLUID
                        if(keep_gpu_csr)
#endif
                        {ghost_refresh_stride_plan_preupload_device();}
                    }
                }
                g_tsub_topo_diag.plan_build += timediff(plan_start, my_second());
            }
        }
    }
    transport_level_gpu_end(keep_gpu_csr && strides_ok && !gradient_neighbors
        ? (transport_device_csr_neighbors() ? transport_device_csr_neighbors() : gizmo_sym_neighbor_list.neighbors) : nullptr, n_pairs);
#if defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && !defined(TRANSPORT_GRADIENTS_DIRECT_FASTPATH)
    if(gradient_neighbors != g_level_gradient_neighbors) {free(gradient_neighbors);}
#endif
}
#endif /* TRANSPORT_SUBCYCLE_CELL_LEVELS */
#ifndef TRANSPORT_SUBCYCLE_CELL_LEVELS
int transport_subcycle_round_step(void) {return 1;}
static int transport_subcycle_last_round(int transport_sub) {return transport_sub == All.Transport_Subcycle_N - 1;}
#endif

int64_t transport_subcycle_prefix_pairs(int n_rows)
{
    if(n_rows <= 0) {return 0;}
    if(n_rows == gizmo_sym_num_active) {return gizmo_sym_neighbor_list.total_pairs;}
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    if(g_level_class_pair_end_valid) {
        for(int c = 0; c < g_level_rows.n_classes; ++c) {
            if(g_level_rows.row_end[c] == n_rows) {return g_level_class_pair_end[c];}
        }
    }
#endif
    return gizmo_sym_csr_offsets()[n_rows];
}

int transport_subcycle_level_row_bounds(int *bounds_out, int max_bounds, int n_rows_limit)
{
    if(!bounds_out || max_bounds <= 0 || n_rows_limit <= 0) {return 0;}
    int n = 0;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    for(int c = 0; c < g_level_rows.n_classes && n < max_bounds - 1; ++c) {
        int r = g_level_rows.row_end[c];
        if(r <= 0) {continue;}
        if(r > n_rows_limit) {r = n_rows_limit;}
        if(n == 0 || r > bounds_out[n - 1]) {bounds_out[n++] = r;}
    }
#endif
    if(n == 0 || bounds_out[n - 1] < n_rows_limit) {bounds_out[n++] = n_rows_limit;}
    return n;
}

/* Exact upper bound on rows that will execute in any later sub-step (s > 0) of
 * the current step, clamped to [0, gizmo_sym_num_active], plus the exact sum of
 * later-round row evaluations in *total_rows_out (when non-null). */
static int transport_substep_later_row_limit(long long *total_rows_out)
{
    const int n_act = gizmo_sym_num_active;
    if(total_rows_out) {*total_rows_out = 0;}
    if(n_act <= 0 || All.Transport_Subcycle_N <= 1) {return 0;}
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    const int step = (g_level_round_step > 0) ? g_level_round_step : 1;
    int max_rows = 0;
    long long sum_rows = 0;
    for(int s = step; s < All.Transport_Subcycle_N; s += step) {
        int r = transport_level_rows_at(s);
        if(r < 0) {r = 0;}
        if(r > n_act) {r = n_act;}
        if(r > max_rows) {max_rows = r;}
        sum_rows += (long long)r;
    }
    if(total_rows_out) {*total_rows_out = sum_rows;}
    return max_rows;
#else
    if(total_rows_out) {*total_rows_out = (long long)n_act * (long long)(All.Transport_Subcycle_N - 1);}
    return n_act;
#endif
}

/* ===== PUBLIC ENTRY POINT ===== */
void transport_subcycle_exchange_fluxes(int transport_sub)
{
    cpu_charge(CPU_MISC, measure_time());
    /* The previous sub-step's kick moved the owners' transported fields; the
       topology is unchanged (nothing drifts inside the loop), so bring the ghost
       copies current in place. If the pool cannot be refreshed, rebuild it and
       the shared CSR collectively rather than flux against stale values. */
    /* Every sub-step is a first one unless the later ones can reuse its Riemann solve; with
       MFM+GALSF that needs the stored pair signal speeds of the current list. */
    int substep_mode = HYDRO_PAIR_SUBSTEP_FIRST, later_ok = 0;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    /* the cells updating at this sub-step; the gradient refresh also covers the cells that updated at the previous one */
    const auto refresh = transport_round_refresh(transport_sub);
    const int n_rows_now = refresh.active_rows;
    const int n_rows_grad = refresh.gradient_rows;
    const struct transport_level_rows levels_now = transport_level_rows_for(transport_sub);
#else
    const int n_rows_now = gizmo_sym_num_active, n_rows_grad = gizmo_sym_num_active;
    const struct transport_level_rows levels_now = {0, 1, {0}};
#endif
#ifdef HYDRO_PAIR_SUBSTEP_REUSES_RIEMANN
    later_ok = 1;
#endif
    if(transport_sub == 0) {g_transport_substep_flush_failed = 0;}
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    static struct ghost_compact_record transport_record = {
        transport_substep_ghost_record_bytes(),
        transport_substep_ghost_pack,
        transport_substep_ghost_unpack,
        transport_substep_ghost_unpack_batch,
        transport_substep_kick_hbm_ensure_host_export,
        transport_substep_ghost_pack_device,
        transport_substep_ghost_unpack_device,
        false, false, false, transport_substep_generic_write_mask()
    };
#else
    static struct ghost_compact_record transport_record = {
        transport_substep_ghost_record_bytes(),
        transport_substep_ghost_pack,
        transport_substep_ghost_unpack,
        NULL,
#ifdef TRANSPORT_SUBSTEP_KICK_COMPACT_HBM
        transport_substep_kick_hbm_ensure_host_export,
#else
        NULL,
#endif
        transport_substep_generic_pack_device_guarded,
        transport_substep_generic_unpack_device_guarded,
        false, false, false, transport_substep_generic_write_mask()
    };
#endif
    /* Always complete any overlapped GPU-direct ghost exchange launched by the previous
     * round's kick BEFORE any stop/flush/release branch so in-flight MPI requests are
     * drained exactly once and received wire payloads unpack into g_substep_dev_cells. */
#ifdef OTH_P0_SCOREBOARD
    /* Pending receives and sends can be rank-local. Align at the uniform
     * substep entrance before testing for a pending exchange. */
    OthSplitScope oth_split_scope(OTH_TSUB, oth_split_enabled && transport_sub > 0, true);
#endif
    int async_ghost_completed = 0;
    if(ghost_refresh_stride_plan_has_pending_async()) {
        const double t_async_ov0 = my_second();
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
        async_ghost_completed = transport_substep_kick_dual_stream_finish_async(&transport_record);
#endif
        if(!async_ghost_completed) {
            async_ghost_completed = ghost_refresh_stride_plan_finish_async(&transport_record);
        }
        /* Credit the overlapped GPU interior flux+kick window executed concurrently with
         * async ghost exchange so the adaptive placement timer does not undercount GPU work. */
        if(async_ghost_completed && !g_substep_run_on_host) {
            gizmo_particle_storage_note_consumer_time(1, timediff(t_async_ov0, my_second()));
        }
    }
    if(gizmo_controlled_stop_local_reason() != NULL) {g_transport_substep_flush_failed = 1;}
    if(transport_sub == 0 && !g_substep_cache_acquired_for_step) {transport_substep_cache_acquire();}
    if(transport_sub == 0) {cpu_charge(CPU_TRANSPORT_FLUX1, measure_time());}   /* the pair signal-speed store the later sub-steps read */
    int refreshed = GHOST_REFRESH_OK;
    if(transport_sub > 0 && NTask > 1 && !async_ghost_completed) {
        if(transport_record.bytes > 0) {
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
            if(g_level_ghost_strides_valid && ghost_provenance_epoch() == g_level_ghost_epoch) {
                if(ghost_refresh_stride_plan_run(&transport_record, refresh.value_class)) {
                    refreshed = GHOST_REFRESH_OK;
                } else {
                    transport_substep_async_drain("tsub_ghost_compact_filtered_fb");
                    if(!hydro_substep_dev_cache_flush_ghosts_to_host(CellP, ghost_get_num_local(), ghost_get_num_ghosts())) {g_transport_substep_flush_failed = 1;}
                    if(g_level_host_strides_uniform) {
                        const struct transport_level_ghost_filter_ctx fctx = {refresh.previous, -1};
                        refreshed = ghost_refresh_values_compact_filtered(&transport_record, transport_level_ghost_filter, &fctx);
                    } else {
                        refreshed = ghost_refresh_values_compact(&transport_record);
                    }
                }
            } else {
                transport_substep_async_drain("tsub_ghost_compact_fb");
                if(!hydro_substep_dev_cache_flush_ghosts_to_host(CellP, ghost_get_num_local(), ghost_get_num_ghosts())) {g_transport_substep_flush_failed = 1;}
                refreshed = ghost_refresh_values_compact(&transport_record);
            }
#else
            transport_substep_async_drain("tsub_ghost_compact_nolevel_fb");
            if(!hydro_substep_dev_cache_flush_ghosts_to_host(CellP, ghost_get_num_local(), ghost_get_num_ghosts())) {g_transport_substep_flush_failed = 1;}
            refreshed = ghost_refresh_values_compact(&transport_record);
#endif
        }   /* nothing to carry: nothing to refresh */
    }
    if(gizmo_controlled_stop_local_reason() != NULL) {g_transport_substep_flush_failed = 1;}
    OTH_SPLIT_FINISH();
    if(refreshed != GHOST_REFRESH_OK) {
        cpu_charge(CPU_TRANSPORT_GHOST, measure_time());
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
        transport_level_clear_strides();
#endif
        transport_substep_rebuild_topology();
        later_ok = 0;
    }
    cpu_charge(CPU_TRANSPORT_GHOST, measure_time());
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
    /* RAII-guarded async gradient completion: under the compile-time gate below (matching
     * hydro_pair_types.h:884-911 where transport_gradient_ghost_fields carries ONLY
     * CosmicRayDiffusionCoeff, and hydro_functions.h:548-573 where SkipCrFlux=true skips all
     * CR reads in HydroPairRowsGeomTeam / HydroPairRows<true,true>), overlap gradient MPI with
     * substep-0 face-geometry evaluation (or sub>0 I_grad + I_flux) on GPU and guarantee
     * exactly-once drain on every exit. */
    struct AsyncGradOverlap {
        const struct ghost_compact_record *rec = nullptr;
        bool active = false;
        bool use_stride = false;
        bool finished = false;
        bool ok = true;
        double wait_wall_s = 0.0;

        bool finish() {
            if(!active || finished) {return ok;}
            finished = true;
            active = false;
            const double t0 = my_second();
            {
                OTH_SPLIT_SCOPE(OTH_TSUB);
                const int fin_ok = use_stride
                    ? ghost_refresh_stride_plan_finish_async(rec)
                    : ghost_corridor_plan_finish_async(rec);
                if(!fin_ok) {
                    g_transport_substep_flush_failed = 1;
                    ok = false;
                }
            }
            const double dt_wait = timediff(t0, my_second());
            wait_wall_s += dt_wait;
            if(dt_wait > 0.0) {cpu_charge_child(CPU_TRANSPORT_GHOST, dt_wait);}
            if(gizmo_controlled_stop_local_reason() != NULL) {
                g_transport_substep_flush_failed = 1;
                ok = false;
            }
            return ok;
        }
        ~AsyncGradOverlap() { (void)finish(); }
    } async_grad;
    auto async_grad_cb = [](void *ctx) -> bool {
        return static_cast<AsyncGradOverlap *>(ctx)->finish();
    };

    static struct ghost_compact_record gradient_record = {
        transport_gradient_ghost_record_bytes(),
        transport_gradient_ghost_pack,
        transport_gradient_ghost_unpack,
        NULL,
        NULL,
        transport_gradient_pack_device_guarded,
        transport_gradient_unpack_device_guarded,
        false, false, false, transport_gradient_write_mask()
    };

    bool grad_refreshed_by_bi = false;
    bool grad_async_started = false;
#if defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) \
    && defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED) && !defined(RADTRANSFER) \
    && !defined(RT_SOLVER_EXPLICIT) && !(defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_ENERGY)) \
    && !defined(RT_COMPGRAD_EDDINGTON_TENSOR) && !defined(RT_M1_SECONDORDER) \
    && !defined(CBE_INTEGRATOR_RADIATION) && (N_CR_PARTICLE_BINS >= 4) && defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) \
    && defined(TRANSPORT_SUBSTEP_KICK_INPLACE_GPU)
    /* Stage 171 Pillar 3: On sub>0 CR-only stride steps, split gradient refresh into boundary
     * (B_send) -> fence+pack+MPI_Isend -> interior (I_grad, unfenced on default stream ahead of
     * I_flux) reusing the existing g_tsub_inplace_exp_rows/int_rows partition (built from
     * ghost_send_home_lookup, a strict superset of every stride plan's d_send_slots for the same
     * ghost_provenance_epoch). Zero extra partition scan, zero extra fence, and 1-to-1 MPI
     * collective lockstep with non-split ranks running the identical AsyncGradOverlap protocol. */
    if(NTask > 1 && gizmo_sym_any_active_global && gradient_record.bytes > 0
       && transport_sub > 0 && later_ok && !g_transport_substep_flush_failed && !g_substep_run_on_host
       && !g_substep_ghosts_compact_only && !gizmo_gpu_is_host_backend()
       && !hydro_substep_default_space_is_host()
       && gizmo_particle_storage_device_reads_in_place()
       && gizmo_mpi_gpu_direct_enabled()
       && g_substep_geom_active && g_substep_geom != nullptr
       && n_rows_grad == n_rows_now && n_rows_grad >= 64
       && g_substep_grad_weights != nullptr
       && g_level_ghost_strides_valid && ghost_provenance_epoch() == g_level_ghost_epoch
       && gradient_record.pack_device(nullptr, nullptr, 0, gradient_record.bytes) != 0
       && gradient_record.unpack_device(nullptr, nullptr, 0, gradient_record.bytes, nullptr, -1) != 0) {
        const int64_t grad_pairs = transport_subcycle_prefix_pairs(n_rows_grad);
        const int *d_exp_rows = nullptr, *d_int_rows = nullptr;
        int n_exp_grad = 0, n_int_grad = 0;
        const int *dev_active_cur = transport_substep_device_active();
        if(dev_active_cur != nullptr && grad_pairs <= g_substep_geom_pairs && grad_pairs <= g_substep_grad_weight_pairs
           && transport_substep_cr_inplace_get_export_split(n_rows_grad, dev_active_cur,
                                                            &d_exp_rows, &n_exp_grad,
                                                            &d_int_rows, &n_int_grad)) {
            /* Launch B_send BEFORE prepare_send() so any precondition decline or launch failure
             * leaves zero MPI_Irecv / async_prepared state orphaned on this rank (1-to-1 collective lockstep). */
            const bool b_ok = (n_exp_grad == 0)
                || transport_gradients_evaluate_gpu_slice(P, CellP, NumPart, n_rows_grad, grad_pairs,
                                                          n_exp_grad, d_exp_rows, transport_sub,
                                                          g_substep_grad_weights, g_substep_grad_weight_pairs);
            if(b_ok) {
                if(n_exp_grad > 0) {transport_mark_hbm_mirror_dirty_rows(n_rows_grad);}
                if(gizmo_controlled_stop_local_reason() != NULL) {g_transport_substep_flush_failed = 1;}
                const int plan_key = refresh.gradient_class;
                const int *d_send_slots = nullptr;
                char *d_send_buf = nullptr;
                int tot_send = 0;
                if(!g_transport_substep_flush_failed
                   && ghost_refresh_stride_plan_async_prepare_send(plan_key, gradient_record.bytes,
                                                                   &d_send_slots, &d_send_buf, &tot_send)) {
                    cpu_charge(CPU_TRANSPORT_FLUXN, measure_time());
                    int pack_aborted = 0;
                    (void)ghost_refresh_stride_plan_async_pack_stage_fence(
                        &gradient_record, plan_key, gradient_record.bytes,
                        d_send_slots, d_send_buf, tot_send, &pack_aborted);
                    if(gizmo_controlled_stop_local_reason() != NULL) {pack_aborted = 1;}
                    /* Always complete begin_async() once prepare_send() succeeded. */
                    (void)ghost_refresh_stride_plan_begin_async(plan_key, gradient_record.bytes, pack_aborted);
                    async_grad.rec = &gradient_record;
                    async_grad.active = true;
                    async_grad.use_stride = true;
                    async_grad.finished = false;
                    async_grad.ok = (pack_aborted == 0);
                    if(pack_aborted) {
                        g_transport_substep_flush_failed = 1;
                        (void)async_grad.finish();
                    }
                    cpu_charge(CPU_TRANSPORT_GHOST, measure_time());
                    if(!pack_aborted && !g_transport_substep_flush_failed) {
                        if(!transport_gradients_evaluate_gpu_slice(P, CellP, NumPart, n_rows_grad, grad_pairs,
                                                                   n_int_grad, d_int_rows, transport_sub,
                                                                   g_substep_grad_weights, g_substep_grad_weight_pairs)) {
                            /* Should not happen once B_send preconditions passed; finish sync safely if so. */
                            (void)async_grad.finish();
                            hydro_transport_gradients_refresh(n_rows_grad, transport_sub,
                                                              g_substep_grad_weights, g_substep_grad_weight_pairs,
                                                              g_substep_run_on_host);
                        }
                        transport_mark_hbm_mirror_dirty_rows(n_rows_grad);
                        if(gizmo_controlled_stop_local_reason() != NULL) {g_transport_substep_flush_failed = 1;}
                    }
                    if(transport_subcycle_last_round(transport_sub)) {hydro_transport_gradients_release();}
                    cpu_charge(CPU_TRANSPORT_FLUXN, measure_time());
                    grad_refreshed_by_bi = true;
                    grad_async_started = true;
                }
            }
        }
    }
#endif

    if(!grad_refreshed_by_bi) {
    /* Gradients from the values this sub-step starts from (sub-step 0: the main pass's are stale by
       the source injection and chemistry since), then what the neighbours read of them to the ghosts. */
    if(!g_transport_substep_flush_failed) {
        hydro_transport_gradients_refresh(n_rows_grad, transport_sub,
                                          g_substep_grad_weights, g_substep_grad_weight_pairs,
                                          g_substep_run_on_host);
        transport_mark_hbm_mirror_dirty_rows(n_rows_grad);
        if(gizmo_controlled_stop_local_reason() != NULL) {g_transport_substep_flush_failed = 1;}
    }
    if(transport_subcycle_last_round(transport_sub)) {hydro_transport_gradients_release();}
    cpu_charge((transport_sub == 0) ? CPU_TRANSPORT_FLUX1 : CPU_TRANSPORT_FLUXN, measure_time());   /* part of the sub-step's flux evaluation */

    if(NTask > 1 && gizmo_sym_any_active_global) {   /* the same on every rank: the refresh is collective */
        if(gradient_record.bytes > 0) {
#if defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) \
    && !defined(RT_SOLVER_EXPLICIT) && !(defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_ENERGY)) \
    && !defined(RT_COMPGRAD_EDDINGTON_TENSOR) && !defined(RT_M1_SECONDORDER) \
    && !defined(CBE_INTEGRATOR_RADIATION) && (N_CR_PARTICLE_BINS >= 4) && defined(TRANSPORT_SUBCYCLE_CELL_LEVELS)
            /* On sub>0, TsubGradRowSplitCache uses zero-fence predicated interior/boundary passes
             * for < 2048 rows (and compacted indirection for >= 2048 rows), allowing AsyncGradOverlap
             * on all sub>0 active counts when later_ok holds. */
            if((transport_sub == 0 || later_ok) && !g_transport_substep_flush_failed && !g_substep_run_on_host
               && !g_substep_ghosts_compact_only && !gizmo_gpu_is_host_backend()
               && !hydro_substep_default_space_is_host()
               && gizmo_particle_storage_device_reads_in_place()
               && gizmo_mpi_gpu_direct_enabled()
               && g_substep_geom_active && g_substep_geom != nullptr && (n_rows_now > 0 || transport_sub > 0)
               && transport_subcycle_prefix_pairs(n_rows_now) <= g_substep_geom_pairs
               /* First-compact pack snapshots ghost gradients ahead of hydro_evaluate_gpu(),
                * so keep round 0 / FIRST mode synchronous until the gradient refresh has unpacked. */
               && ((transport_sub > 0 && later_ok) || !hydro_substep_dev_cache_can_run_first_compact(n_rows_now, transport_subcycle_prefix_pairs(n_rows_now)))
               && gradient_record.pack_device(nullptr, nullptr, 0, gradient_record.bytes) != 0
               && gradient_record.unpack_device(nullptr, nullptr, 0, gradient_record.bytes, nullptr, -1) != 0) {
                const bool use_stride = (g_level_ghost_strides_valid && ghost_provenance_epoch() == g_level_ghost_epoch);
                /* On sub>0, synchronous fallback uses stride plan only (never corridor); keep
                 * sub>0 async strictly stride-only so idle and busy ranks match protocols 1-to-1. */
                const bool use_corridor = (transport_sub == 0) && !use_stride && ghost_corridor_plan_is_valid();
                if(use_stride || use_corridor) {
                    const int plan_key = use_stride
                        ? refresh.gradient_class
                        : (g_tsub_inactive_grads_certified ? GHOST_CORRIDOR_ACTIVE_GAS : GHOST_CORRIDOR_ALL_GAS);
                    const int *d_send_slots = nullptr;
                    char *d_send_buf = nullptr;
                    int tot_send = 0;
                    const int prep_ok = use_stride
                        ? ghost_refresh_stride_plan_async_prepare_send(plan_key, gradient_record.bytes,
                                                                       &d_send_slots, &d_send_buf, &tot_send)
                        : ghost_corridor_plan_async_prepare_send(plan_key, gradient_record.bytes,
                                                                 &d_send_slots, &d_send_buf, &tot_send);
                    if(prep_ok) {
                        int pack_aborted = 0;
                        if(use_stride) {
                            (void)ghost_refresh_stride_plan_async_pack_stage_fence(
                                &gradient_record, plan_key, gradient_record.bytes,
                                d_send_slots, d_send_buf, tot_send, &pack_aborted);
                        } else {
                            (void)ghost_corridor_plan_async_pack_stage_fence(
                                &gradient_record, plan_key, gradient_record.bytes,
                                d_send_slots, d_send_buf, tot_send, &pack_aborted);
                        }
                        if(gizmo_controlled_stop_local_reason() != NULL) {pack_aborted = 1;}
                        if(use_stride) {
                            (void)ghost_refresh_stride_plan_begin_async(plan_key, gradient_record.bytes, pack_aborted);
                        } else {
                            (void)ghost_corridor_plan_begin_async(plan_key, gradient_record.bytes, pack_aborted);
                        }
                        async_grad.rec = &gradient_record;
                        async_grad.active = true;
                        async_grad.use_stride = use_stride;
                        async_grad.finished = false;
                        async_grad.ok = (pack_aborted == 0);
                        if(pack_aborted) {
                            g_transport_substep_flush_failed = 1;
                            (void)async_grad.finish();
                        }
                        grad_async_started = true;
                    }
                }
            }
#endif
            if(!grad_async_started) {
            OTH_SPLIT_SCOPE(OTH_TSUB);
            int grad_refreshed = GHOST_REFRESH_OK;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
            if(g_level_ghost_strides_valid && ghost_provenance_epoch() == g_level_ghost_epoch) {
                if(ghost_refresh_stride_plan_run(&gradient_record, refresh.gradient_class)) {
                    grad_refreshed = GHOST_REFRESH_OK;
                } else {
                    transport_substep_async_drain("tsub_grad_compact_filtered_fb");
                    if(g_level_host_strides_uniform) {
                        const struct transport_level_ghost_filter_ctx fctx = {refresh.now, refresh.previous};
                        grad_refreshed = ghost_refresh_values_compact_filtered(&gradient_record, transport_level_ghost_filter, &fctx);
                    } else {
                        grad_refreshed = ghost_refresh_values_compact(&gradient_record);
                    }
                }
            } else {
                const int grad_corridor_range = g_tsub_inactive_grads_certified
                    ? GHOST_CORRIDOR_ACTIVE_GAS : GHOST_CORRIDOR_ALL_GAS;
                if(transport_sub != 0 ||
                   !ghost_corridor_plan_run(&gradient_record, grad_corridor_range)) {
                    transport_substep_async_drain("tsub_grad_compact_fb");
                    grad_refreshed = ghost_refresh_values_compact(&gradient_record);
                }
            }
#else
            transport_substep_async_drain("tsub_grad_compact_nolevel_fb");
            grad_refreshed = ghost_refresh_values_compact(&gradient_record);
#endif
            if(grad_refreshed != GHOST_REFRESH_OK) {
                cpu_charge(CPU_TRANSPORT_GHOST, measure_time());
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                transport_level_clear_strides();
#endif
                transport_substep_rebuild_topology();   /* re-imports whole cells, refreshed gradients with them */
                later_ok = 0;
            }
            }
        }
    }
    cpu_charge(CPU_TRANSPORT_GHOST, measure_time());
    } /* !grad_refreshed_by_bi */
#endif
    int64_t csr_pairs_now = transport_subcycle_prefix_pairs(n_rows_now);
#ifdef HYDRO_PAIR_SUBSTEP_REUSES_RIEMANN
    if(g_substep_geom_active && transport_sub > 0 && csr_pairs_now > g_substep_geom_pairs) {later_ok = 0;}
#ifdef GALSF
    if(!g_substep_geom_active && !g_substep_vsig) {later_ok = 0;}
#endif
#endif
    if(transport_sub > 0 && later_ok) {substep_mode = HYDRO_PAIR_SUBSTEP_LATER;}
#ifdef HYDRO_PAIR_SUBSTEP_REUSES_RIEMANN
    else if(transport_sub > 0 &&
            (hydro_substep_dev_cache_is_cells_active() || transport_substep_kick_hbm_is_active() || csr_pairs_now > 16000000LL)) {
        if(g_transport_rows.sorted_on_device && !gizmo_sym_active_indices) {
            if(!transport_require_host_rows(TransportHostRows::LazyFallback)) {g_transport_substep_flush_failed = 1;}
        }
        if(!hydro_substep_dev_cache_flush_ghosts_to_host(CellP, ghost_get_num_local(), ghost_get_num_ghosts())) {g_transport_substep_flush_failed = 1;}
        if(!transport_substep_kick_hbm_flush_and_release(P, CellP)) {g_transport_substep_flush_failed = 1;}
        hydro_substep_dev_cache_release();
#ifdef TRANSPORT_SUBSTEP_KICK_INPLACE_GPU
        transport_substep_kick_inplace_gpu_invalidate();
#endif
    }
#endif
#ifdef HYDRO_PAIR_SUBSTEP_CACHED_GEOM
    int direct_substep_out = (substep_mode == HYDRO_PAIR_SUBSTEP_LATER && g_substep_geom_active && csr_pairs_now <= g_substep_geom_pairs) ? 1 : 0;
#else
    int direct_substep_out = 0;
#endif
    bool ghost_wakeups_zeroed = false;
    const bool tsub_prezeroed_gpu_wb = (gizmo_particle_storage_device_reads_in_place() != 0
            && gizmo_gpu_is_host_backend() == 0
            && !gizmo_gpu_memory_is_host_coherent());
    if(!g_transport_substep_flush_failed && substep_mode == HYDRO_PAIR_SUBSTEP_FIRST && n_rows_now > 0
       && g_substep_vsig == NULL
       && hydro_substep_dev_cache_can_run_first_compact(n_rows_now, csr_pairs_now)) {
        const bool prepare_kick = All.Transport_Subcycle_N >= 2 && g_substep_geom_active;
        const bool dev_only_first = (gizmo_particle_storage_is_device_resident() != 0
            && !g_substep_run_on_host
            && hydro_substep_dev_cache_can_pack_first_device_only(n_rows_now, N_gas, ghost_get_num_local(), ghost_get_num_ghosts()));
        int packed_first = 0;
        if(dev_only_first) {
            packed_first = hydro_substep_dev_cache_pack_first(P, CellP, N_gas, ghost_get_num_local(), ghost_get_num_ghosts(),
                                                              gizmo_sym_active_indices, n_rows_now,
                                                              gizmo_sym_csr_offsets(),
                                                              gizmo_sym_neighbor_list.neighbors,
                                                              prepare_kick, tsub_prezeroed_gpu_wb, ghost_wakeups_zeroed);
        }
        if(!packed_first && (!dev_only_first || !gizmo_sym_active_indices)
           && gizmo_controlled_stop_local_reason() == NULL
           && transport_require_host_rows(TransportHostRows::LazyPackFirst)) {
            packed_first = hydro_substep_dev_cache_pack_first(P, CellP, N_gas, ghost_get_num_local(), ghost_get_num_ghosts(),
                                                              gizmo_sym_active_indices, n_rows_now,
                                                              gizmo_sym_csr_offsets(),
                                                              gizmo_sym_neighbor_list.neighbors,
                                                              prepare_kick, tsub_prezeroed_gpu_wb, ghost_wakeups_zeroed);
        }
        if(packed_first) {
            direct_substep_out = 1;
            /* Prepare pure-HBM GPU kick state (O(n_rows_now)) when multi-substep loop runs in HBM;
             * sets defer_out_dl=1 so Dt_Rad_* stays in HBM across all sub-steps. */
            if(prepare_kick) {
                unsigned wire_classes = 0;
                const struct transport_level_rows *levels_opt = nullptr;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                levels_opt = &g_level_rows;
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
                // The boundary pipeline runs only on nonfinal cached-flux rounds.
                if(All.Transport_Subcycle_N > 2 && g_level_ghost_strides_valid) {
                    const int last_class = transport_level_floor_log2(All.Transport_Subcycle_N - 2);
                    wire_classes = g_level_overlap_class_mask & ((1u << (last_class + 1)) - 1);
                }
#endif
#endif
                if(!transport_substep_kick_hbm_prepare(P, CellP, gizmo_sym_active_indices, n_rows_now, wire_classes, levels_opt)
                   && !gizmo_sym_active_indices && gizmo_controlled_stop_local_reason() == NULL
                   && transport_require_host_rows(TransportHostRows::LazyPackFirst)) {
                    transport_substep_kick_hbm_prepare(P, CellP, gizmo_sym_active_indices, n_rows_now, wire_classes, levels_opt);
                }
                const int enable_direct_gh = (!g_substep_run_on_host && hydro_substep_dev_cache_is_cells_active()
                                              && transport_substep_kick_hbm_is_active()) ? 1 : 0;
                hydro_substep_dev_cache_set_direct_ghost_recv(enable_direct_gh);
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
                if(enable_direct_gh && ghost_refresh_stride_plan_gpu_direct_ready()
                   && hydro_substep_dev_cache_can_pack_ghosts_device()) {
                    ghost_refresh_stride_plan_preupload_device();
                }
#endif
            }
        }
        if(gizmo_controlled_stop_local_reason() != NULL) {g_transport_substep_flush_failed = 1;}
    }
    if(transport_sub == 0 && g_substep_ghosts_compact_only) {
        const int need_full_local = (g_substep_run_on_host
                                     || (All.Transport_Subcycle_N > 1 && !g_substep_geom_active)
                                     || (n_rows_now > 0 && !direct_substep_out)) ? 1 : 0;
        if(transport_substep_ensure_full_ghosts_if_needed(need_full_local)) {
            direct_substep_out = 0;
            later_ok = 0;
            csr_pairs_now = transport_subcycle_prefix_pairs(n_rows_now);
        }
        // A full refresh replaces P and may have copied the owner's wakeup into a ghost.
        if(!g_substep_ghosts_compact_only) {ghost_wakeups_zeroed = false;}
    }
    /* On unified-memory GPU or host-default builds where CellP_gpu aliases CellP_host,
     * the non-cached substep kernel can write transport Dt_* directly into CellP[ii],
     * eliminating full hydro_data_out allocation, staging copy, and host scatter on
     * configs without HYDRO_PAIR_SUBSTEP_CACHED_GEOM (e.g., TRANSPORT_SUBCYCLE_COOLING
     * or COSMIC_RAY_FLUID). Discrete-HBM builds keep direct_substep_out=0 here. */
    if(!direct_substep_out && !g_transport_substep_flush_failed
       && substep_mode != HYDRO_PAIR_HYDRO_PASS
       && (gizmo_particle_storage_device_reads_in_place() || g_substep_run_on_host)) {
        direct_substep_out = 1;
    }
    if(!g_transport_substep_flush_failed && !direct_substep_out) {
        transport_flux_initial_operations(n_rows_now);
    }
    (void)n_rows_grad;

    /* GPU/neighbor-list path: reuse the hydro GPU kernel with the symmetric CSR list.
       The hydro kernel computes face geometry + RT fluxes (via rt_diffusion_explicit.h);
       we scatter only the RT output fields and discard the hydro force outputs.
       On compact HBM sub-steps (direct_substep_out=1), the kernel writes transport Dt_*
       directly into CellP[ii] (skipping hydro_out alloc/copy and serial scatter loops). */
    {
        struct hydro_data_out *hydro_out = direct_substep_out
            ? NULL
            : (struct hydro_data_out *) mymalloc("transport_hydro_out",
                (n_rows_now > 0 ? n_rows_now : 1) * sizeof(struct hydro_data_out));

        if(substep_mode == HYDRO_PAIR_SUBSTEP_FIRST) {
            ghost_writeback_finish_wakeup_prezeroed_gpu_async();
            const int num_local = ghost_get_num_local();
            const int num_ghosts_wb = ghost_get_num_ghosts();
            if(!ghost_wakeups_zeroed && !(tsub_prezeroed_gpu_wb && (n_rows_now <= 0 || g_transport_substep_flush_failed))) {
                const int allow_async_zero = (tsub_prezeroed_gpu_wb && !g_substep_run_on_host
                                              && !g_transport_substep_flush_failed && n_rows_now > 0) ? 1 : 0;
                hydro_substep_zero_ghost_wakeup_gpu(num_local, num_ghosts_wb, g_substep_run_on_host, allow_async_zero);
                if(gizmo_controlled_stop_local_reason() != NULL) {g_transport_substep_flush_failed = 1;}
            }
            if(tsub_prezeroed_gpu_wb) {
                ghost_writeback_begin_wakeup_prezeroed_gpu();
            } else {
                ghost_writeback_begin_bundle(transport_substep_ghost_writeback_bundle_ptr());
            }
        }
        if(substep_mode == HYDRO_PAIR_SUBSTEP_LATER) {
            const int n_grad_dirty =
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
                n_rows_grad;
#else
                0;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
            const int gh_filt_ok = (g_level_ghost_strides_valid && g_level_host_strides_populated
                                    && ghost_provenance_epoch() == g_level_ghost_epoch) ? 1 : 0;
            const int *gh_strides = gh_filt_ok ? g_level_slot_stride.data() : NULL;
            const int gh_stride_len = gh_filt_ok ? (int)g_level_slot_stride.size() : 0;
            const int gh_s_a = refresh.previous;
            const int gh_s_b =
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
                refresh.now;
#else
                -1;
#endif
#else
            const int gh_filt_ok = 0, gh_stride_len = 0, gh_s_a = -1, gh_s_b = -1;
            const int *gh_strides = NULL;
#endif
            if(!g_transport_substep_flush_failed) {
                hydro_substep_dev_cache_sync_cells(P, CellP, N_gas,
                                                   ghost_get_num_local(), ghost_get_num_ghosts(),
                                                   gizmo_sym_active_indices, n_grad_dirty, n_rows_now,
                                                   gh_filt_ok, gh_strides, gh_stride_len, gh_s_a, gh_s_b);
                if(gizmo_controlled_stop_local_reason() != NULL) {g_transport_substep_flush_failed = 1;}
            }
            if(transport_substep_kick_hbm_is_active() && !hydro_substep_dev_cache_is_cells_active()) {
                if(!transport_substep_kick_hbm_flush_and_release(P, CellP)) {g_transport_substep_flush_failed = 1;}
            }
        }
        bool queued_with_kick = false;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE)
        const bool try_kick_pipeline = !g_transport_substep_flush_failed
            && substep_mode == HYDRO_PAIR_SUBSTEP_LATER && direct_substep_out && !g_substep_run_on_host;
#if defined(TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE) && defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
        if(!try_kick_pipeline && transport_substep_wire_census_enabled()
           && substep_mode == HYDRO_PAIR_SUBSTEP_LATER && transport_level_overlap_class(transport_sub) >= 0) {
            transport_substep_note_skipped_wire_producer(n_rows_now, g_transport_substep_flush_failed,
                                                        g_substep_run_on_host || g_substep_kick_run_on_host);
        }
#endif
        if(try_kick_pipeline) {
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
            /* Ensure any in-flight async gradient refresh unpacks before queuing a kick-pipelined
             * flux consumer that bypasses hydro_evaluate_gpu()'s interior/boundary split. */
            if(async_grad.active && !async_grad.finish()) {g_transport_substep_flush_failed = 1;}
#endif
            if(!g_transport_substep_flush_failed) {
                queued_with_kick = transport_substep_kick_prepare_round(n_rows_now,
                    transport_level_overlap_class(transport_sub), transport_subcycle_last_round(transport_sub),
                    g_substep_geom, g_substep_geom_pairs);
            }
        }
#endif
        if(!g_transport_substep_flush_failed && !queued_with_kick && n_rows_now > 0) {   /* nothing to evaluate on a rank with no updating cell (no collectives inside) */
            if((g_substep_run_on_host || !direct_substep_out)
               && !transport_require_host_rows(TransportHostRows::LazyFallback)) {
                g_transport_substep_flush_failed = 1;
            }
        }
        if(!g_transport_substep_flush_failed && !queued_with_kick && n_rows_now > 0) {
            const double t_tsub_eval0 = my_second();
            bool (*eval_after_geom_cb)(void *) = nullptr;
            void *eval_after_geom_ctx = nullptr;
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
            if(async_grad.active) {
                eval_after_geom_cb = +async_grad_cb;
                eval_after_geom_ctx = (void *)&async_grad;
            }
#endif
            hydro_evaluate_gpu(P, CellP, NumPart,
                               gizmo_sym_active_indices, n_rows_now,
                               gizmo_sym_csr_offsets(),
                               gizmo_sym_neighbor_list.neighbors,
                               csr_pairs_now,
                               (void *)hydro_out, substep_mode, g_substep_vsig,
                               g_substep_geom_active ? g_substep_geom : NULL,
                               g_substep_geom_active ? g_substep_geom_pairs : 0,
                               levels_now, direct_substep_out, g_substep_run_on_host,
                               eval_after_geom_cb, eval_after_geom_ctx);
            const double eval_wall_s = timediff(t_tsub_eval0, my_second());
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
            const double gpu_eval_s = (eval_wall_s > async_grad.wait_wall_s) ? (eval_wall_s - async_grad.wait_wall_s) : 0.0;
#else
            const double gpu_eval_s = eval_wall_s;
#endif
            gizmo_particle_storage_note_consumer_time(g_substep_run_on_host ? 0 : 1, gpu_eval_s);
            transport_mark_hbm_mirror_dirty_rows(n_rows_now);
            if(gizmo_controlled_stop_local_reason() != NULL) {g_transport_substep_flush_failed = 1;}
        }
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
        /* Guarantee completion on every path (e.g. n_rows_now==0, early return, skip, or error). */
        if(async_grad.active && !async_grad.finish()) {g_transport_substep_flush_failed = 1;}
#endif
        if(substep_mode == HYDRO_PAIR_SUBSTEP_FIRST) {
            hydro_substep_wakeup_zero_drain_if_pending();
            if(gizmo_controlled_stop_local_reason() != NULL) {g_transport_substep_flush_failed = 1;}
            const int skip_local_scan = (g_transport_substep_flush_failed || n_rows_now <= 0 || !hydro_evaluate_gpu_last_call_had_wakeup()) ? 1 : 0;
            if(tsub_prezeroed_gpu_wb) {
                /* Post async wakeup writeback on rank-uniform round 0; drained unconditionally by
                 * transport_subcycle_finish_topology() and transport_substep_rebuild_topology(). */
                if(transport_sub == 0) {
                    ghost_writeback_begin_wakeup_prezeroed_gpu_async("transport_substep", skip_local_scan, g_substep_run_on_host);
                } else {
                    ghost_writeback_end_wakeup_prezeroed_gpu("transport_substep", skip_local_scan, g_substep_run_on_host);
                }
            } else {
                ghost_writeback_end_bundle_ex(transport_substep_ghost_writeback_bundle_ptr(), skip_local_scan);
            }
        }

        if(!direct_substep_out) {
            /* Scatter only the transport (RT and cosmic-ray) rate outputs; discard the hydro forces */
            if(!g_transport_substep_flush_failed) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows_now))
#endif
            for(int aa = 0; aa < n_rows_now; aa++) {
                int ii = gizmo_sym_active_indices[aa];
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_ENERGY)
                for(int kf=0; kf<N_RT_FREQ_BINS; kf++)
                    CellP[ii].Dt_Rad_E_gamma[kf] += hydro_out[aa].Dt_Rad_E_gamma[kf];
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                for(int kf=0; kf<N_RT_FREQ_BINS; kf++)
                    CellP[ii].Dt_Rad_Flux[kf] += hydro_out[aa].Dt_Rad_Flux[kf];
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
                CellP[ii].Dt_Rad_E_gamma_T_weighted_IR += hydro_out[aa].Dt_Rad_E_gamma_T_weighted_IR;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_INTENSITIES)
                for(int kf=0; kf<N_RT_FREQ_BINS; kf++) {for(int k_dir=0; k_dir<N_RT_INTENSITY_BINS; k_dir++) {CellP[ii].Dt_Rad_Intensity[kf][k_dir] += hydro_out[aa].Dt_Rad_Intensity[kf][k_dir];}}
#endif
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
                for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) for(int km=0;km<9;km++)
                    CellP[ii].CBE_Rad_moments_dt[kf][kb][km]+=hydro_out[aa].CBE_Rad_moments_dt[kf][kb][km];
#ifdef RT_INFRARED
                for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) CellP[ii].CBE_Rad_IR_S_dt[kb]+=hydro_out[aa].CBE_Rad_IR_S_dt[kb];
#endif
#endif
#ifdef COSMIC_RAY_FLUID
                for(int kb=0; kb<N_CR_PARTICLE_BINS; kb++) {
                    CellP[ii].DtCosmicRayEnergy[kb] += hydro_out[aa].DtCosmicRayEnergy[kb];
#if defined(CRFLUID_EVOLVE_SPECTRUM)
                    CellP[ii].DtCosmicRay_Number_in_Bin[kb] += hydro_out[aa].DtCosmicRay_Number_in_Bin[kb];
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                    for(int kAlf=0; kAlf<2; kAlf++) {CellP[ii].DtCosmicRayAlfvenEnergy[kb][kAlf] += hydro_out[aa].DtCosmicRayAlfvenEnergy[kb][kAlf];}
#endif
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_EVOLVE_SPECTRUM)
                    CellP[ii].DtCosmicRayEnergy[kb] += CellP[ii].DtCosmicRayEnergy_StreamingLoss[kb]; /* hydro-pass streaming loss, held over the step like its gas-heating counterpart */
#endif
                }
#endif
            }
            }

            myfree(hydro_out);
        }
    }

    /* add back the radiation pressure work terms saved during the hydro pass.
       The flux exchange zeroed Dt_Rad_E_gamma and recomputed only transport fluxes;
       the work terms must be re-added so each sub-step's kick includes them.
       (Already fused into the direct writeback when direct_later_out=1.) */
#if defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_ENERGY)
    if(!direct_substep_out && !g_transport_substep_flush_failed) {
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows_now))
#endif
        for(int aa = 0; aa < n_rows_now; aa++) {
            int i = gizmo_sym_active_indices[aa];
#else
        step_materialize_active();
        const int n_act = (int)ActiveParticleList.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_act))
#endif
        for(int aa = 0; aa < n_act; aa++) {
            int i = ActiveParticleList[aa];
#endif
            if(P[i].Type != 0 || P[i].Mass <= 0) continue;
            for(int kf=0; kf<N_RT_FREQ_BINS; kf++)
                CellP[i].Dt_Rad_E_gamma[kf] += CellP[i].Dt_Rad_E_gamma_Work[kf];
        }
    }
#endif

    if(transport_subcycle_last_round(transport_sub) && !transport_substep_kick_hbm_is_active()
#ifdef TRANSPORT_SUBSTEP_KICK_INPLACE_GPU
       && hydro_substep_dev_cache_is_cells_active()
#endif
    ) {
        transport_substep_cache_release();
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
        transport_level_clear_strides();
#endif
    }
    const double flux_dt = measure_time();
    cpu_charge((transport_sub == 0) ? CPU_TRANSPORT_FLUX1 : CPU_TRANSPORT_FLUXN, flux_dt);
}


/* ======================================================================================== */
/* ===== KICK ============================================================================= */
/* ======================================================================================== */

void transport_subcycle_kick(int transport_sub)
{
    transport_substep_kick_note_causal_round();
    cpu_charge(CPU_MISC, measure_time());
    const double t_tsub_kick0 = my_second();
    double sub_frac = All.Transport_Subcycle_dt_fraction;
    const int is_last = transport_subcycle_last_round(transport_sub);
    if(gizmo_controlled_stop_local_reason() != NULL) {g_transport_substep_flush_failed = 1;}
    if(g_transport_substep_flush_failed) {
        if(is_last) {
            transport_substep_cache_release();
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
            transport_level_clear_strides();
#endif
        } else {
            transport_substep_async_drain("transport_subcycle_kick_abort");
        }
        cpu_charge(CPU_TRANSPORT_KICK, measure_time());
        return;
    }
    const int was_hbm_active = transport_substep_kick_hbm_is_active();
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    /* the cells updating at this sub-step (the first rows of the list), each over the sub-steps its update covers */
    const int n_act = transport_level_rows_at(transport_sub);
    const struct transport_level_rows levels_now = transport_level_rows_for(transport_sub);
#ifdef TRANSPORT_SUBSTEP_KICK_INPLACE_GPU
#if defined(COSMIC_RAY_FLUID)
    const int kick_gpu_mode = 1; /* keep CR kick on GPU across stride substeps to avoid XNACK bounce */
#elif defined(TSUB_RT_GPU_PIPELINE_ELIGIBLE)
    const int kick_gpu_mode = (gizmo_particle_storage_device_reads_in_place()
                               && !gizmo_gpu_memory_is_host_coherent()) ? 1 : 0;
#else
    const int kick_gpu_mode = 0; /* preserve original GPUParticleLoopOffloadMinCount threshold for RT-only */
#endif
    const int kick_backend = (g_substep_kick_run_on_host || gizmo_sym_num_active <= 0) ? -1 : kick_gpu_mode;
    if(!was_hbm_active && (transport_sub == 0 || !transport_substep_kick_inplace_gpu_is_valid())) {
        (void)transport_substep_kick_inplace_gpu_prepare(gizmo_sym_active_indices, gizmo_sym_num_active, kick_backend, /*can_borrow_dev_csr=*/1);
    }
    int inplace_async_class = -1;
    size_t inplace_async_rb = 0;
#if defined(COSMIC_RAY_FLUID) && !defined(RADTRANSFER) && !defined(COOLING_OPERATOR_SPLIT) \
    && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_INJECTION_AT_SHOCKS) \
    && (N_CR_PARTICLE_BINS >= 4) && !defined(RT_SOLVER_EXPLICIT) \
    && !(defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING))
    if(!is_last && NTask > 1 && g_level_ghost_strides_valid
       && ghost_provenance_epoch() == g_level_ghost_epoch
       && !g_substep_run_on_host && !g_substep_kick_run_on_host) {
        const size_t cr_rb = transport_substep_ghost_record_bytes();
        if(cr_rb > 0) {
            inplace_async_class = transport_level_stride_class_for_round(transport_sub);
            inplace_async_rb = cr_rb;
        }
    }
#endif
    if(!was_hbm_active && transport_subcycle_kick_inplace_gpu(n_act, sub_frac, levels_now, 1, kick_backend,
                                                              inplace_async_class, inplace_async_rb)) {
        if(is_last) {
            /* Single fence drains deferred flux+kick kernels, checks GPU errors, and releases CSR/borrowed pointer. */
            transport_substep_cache_release();
            transport_level_clear_strides();
#if defined(SINK_CR_INJECTION_AT_TERMINATION)
            if(Flag_FullStep && gizmo_controlled_stop_local_reason() == NULL) {
                transport_substep_cr_sink_finish_fullstep_check();
            }
#endif
        }
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
        else {
            transport_substep_async_drain("transport_subcycle_kick_substep_cooling");
        }
#endif
        if(gizmo_controlled_stop_local_reason() != NULL) {
            g_transport_substep_flush_failed = 1;
        } else {
#if defined(RADTRANSFER) && (defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE))
            if(n_act > 0 && host_walk_shadow_is_populated()) {
                const int *d_shadow_act = nullptr;
                if(g_transport_rows.sorted_on_device || g_transport_rows.gpu_sorted) {
                    d_shadow_act = transport_level_gpu_sorted_active();
                } else if(!g_transport_rows.any_reordered
                          && gizmo_sym_neighbor_list_device.d_active
                          && gizmo_sym_neighbor_list_device.num_active == gizmo_sym_num_active
                          && n_act <= gizmo_sym_num_active) {
                    d_shadow_act = gizmo_sym_neighbor_list_device.d_active;
                } else if(gizmo_sym_neighbor_list_device.d_active
                          && gizmo_sym_neighbor_list_device.num_active == n_act
                          && gizmo_sym_num_active == n_act) {
                    d_shadow_act = gizmo_sym_neighbor_list_device.d_active;
                }
                if(d_shadow_act) {
                    host_walk_shadow_update_device_indices(d_shadow_act, n_act);
                } else if(!transport_require_host_rows(TransportHostRows::LevelHost)) {
                    g_transport_substep_flush_failed = 1;
                } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_act))
#endif
                    for(int _a = 0; _a < n_act; _a++) {
                        int i = gizmo_sym_active_indices[_a];
                        if(P[i].Type == 0 && P[i].Mass > 0) {host_walk_shadow_update_particle(i);}
                    }
                }
            }
#endif
        }
        hydro_substep_dev_cache_mark_cpu_kicked(n_act, 0);
        transport_mark_hbm_mirror_dirty_rows(n_act);
        gizmo_particle_storage_note_consumer_time(1, timediff(t_tsub_kick0, my_second()));
        cpu_charge(CPU_TRANSPORT_KICK, measure_time());
        return;
    }
#endif
    if(was_hbm_active) {
        const int overlap_c_max = transport_level_overlap_class(transport_sub);
        const int hbm_ok = transport_substep_kick_hbm_run(P, CellP, n_act, sub_frac, levels_now, 1, is_last, overlap_c_max);
        transport_mark_hbm_mirror_dirty_rows(n_act);
        if(gizmo_controlled_stop_local_reason() != NULL) {g_transport_substep_flush_failed = 1;}
        if(is_last) {
            transport_substep_cache_release();
            transport_level_clear_strides();
        }
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
        else {
            transport_substep_async_drain("transport_subcycle_kick_hbm_cooling");
        }
#endif
        if(hbm_ok) {
            gizmo_particle_storage_note_consumer_time(1, timediff(t_tsub_kick0, my_second()));
            cpu_charge(CPU_TRANSPORT_KICK, measure_time());
            return;
        }
    }
    transport_substep_async_drain("transport_subcycle_kick_host_fallback");
    if(n_act > 0 && !transport_require_host_rows(TransportHostRows::LazyFallback)) {
        g_transport_substep_flush_failed = 1;
        if(is_last) {
            transport_substep_cache_release();
            transport_level_clear_strides();
        }
        cpu_charge(CPU_TRANSPORT_KICK, measure_time());
        return;
    }
#if !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS)
    const int prepack_kick = (!is_last && hydro_substep_dev_cache_can_prepack_kick(n_act)) ? 1 : 0;
#else
    const int prepack_kick = 0;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_act))
#endif
    for(int _a = 0; _a < n_act; _a++) {
        int i = gizmo_sym_active_indices[_a];
        if(P[i].Type != 0 || P[i].Mass <= 0) {
            if(prepack_kick) {hydro_substep_dev_cache_prepack_row(_a, -1, NULL, NULL);}
            continue;
        }
        const int span = transport_level_span_of_row(levels_now, _a);
        double sub_dt = get_particle_timestep_in_physical(i, P) * sub_frac;
        if(sub_dt <= 0) {
            if(prepack_kick) {hydro_substep_dev_cache_prepack_row(_a, i, &P[i], &CellP[i]);}
            continue;
        }
#else
    (void)transport_sub;
    {
        const struct transport_level_rows no_levels = {0, 1, {0}};
        if(was_hbm_active) {
            const int hbm_ok = transport_substep_kick_hbm_run(P, CellP, gizmo_sym_num_active, sub_frac, no_levels, 0, is_last);
            transport_mark_hbm_mirror_dirty_rows(gizmo_sym_num_active);
            if(gizmo_controlled_stop_local_reason() != NULL) {g_transport_substep_flush_failed = 1;}
            if(is_last) {transport_substep_cache_release();}
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
            else {transport_substep_async_drain("transport_subcycle_kick_hbm_cooling");}
#endif
            if(hbm_ok) {
                gizmo_particle_storage_note_consumer_time(1, timediff(t_tsub_kick0, my_second()));
                cpu_charge(CPU_TRANSPORT_KICK, measure_time());
                return;
            }
        }
    }
    step_materialize_active();
    const int n_act = (int)ActiveParticleList.size();
#ifdef TRANSPORT_SUBSTEP_KICK_INPLACE_GPU
#if defined(COSMIC_RAY_FLUID)
    const int kick_gpu_mode = 1;
#elif defined(TSUB_RT_GPU_PIPELINE_ELIGIBLE)
    const int kick_gpu_mode = (gizmo_particle_storage_device_reads_in_place()
                               && !gizmo_gpu_memory_is_host_coherent()) ? 1 : 0;
#else
    const int kick_gpu_mode = 0;
#endif
    const int kick_backend = (g_substep_kick_run_on_host || n_act <= 0) ? -1 : kick_gpu_mode;
    if(!was_hbm_active && (transport_sub == 0 || !transport_substep_kick_inplace_gpu_is_valid())) {
        (void)transport_substep_kick_inplace_gpu_prepare(ActiveParticleList.data(), n_act, kick_backend, /*can_borrow_dev_csr=*/0);
    }
    if(!was_hbm_active) {
        const struct transport_level_rows no_levels = {0, 1, {0}};
        if(transport_subcycle_kick_inplace_gpu(n_act, sub_frac, no_levels, 0, kick_backend)) {
            if(is_last) {
                transport_substep_cache_release();
            }
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
            else {
                transport_substep_async_drain("transport_subcycle_kick_substep_cooling");
            }
#endif
            if(gizmo_controlled_stop_local_reason() != NULL) {
                g_transport_substep_flush_failed = 1;
            } else {
#if defined(RADTRANSFER) && (defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE))
                if(n_act > 0 && host_walk_shadow_is_populated()) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_act))
#endif
                    for(int _a = 0; _a < n_act; _a++) {
                        int i = ActiveParticleList[_a];
                        if(P[i].Type == 0 && P[i].Mass > 0) {host_walk_shadow_update_particle(i);}
                    }
                }
#endif
            }
            hydro_substep_dev_cache_mark_cpu_kicked(n_act, 0);
            tsub_hbm_mirror_mark_dirty_list(ActiveParticleList.data(), n_act);
            gizmo_particle_storage_note_consumer_time(1, timediff(t_tsub_kick0, my_second()));
            cpu_charge(CPU_TRANSPORT_KICK, measure_time());
            return;
        }
    }
#endif
    transport_substep_async_drain("transport_subcycle_kick_host_fallback");
#if !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS)
    const int prepack_kick = (!is_last && hydro_substep_dev_cache_can_prepack_kick(n_act)) ? 1 : 0;
#else
    const int prepack_kick = 0;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_act))
#endif
    for(int _a = 0; _a < n_act; _a++) {
        int idx = ActiveParticleList[_a];
        if(P[idx].Type != 0 || P[idx].Mass <= 0) {
            if(prepack_kick) {hydro_substep_dev_cache_prepack_row(_a, -1, NULL, NULL);}
            continue;
        }
        int i = idx;
        double sub_dt = get_particle_timestep_in_physical(i, P) * sub_frac;
        if(sub_dt <= 0) {
            if(prepack_kick) {hydro_substep_dev_cache_prepack_row(_a, i, &P[i], &CellP[i]);}
            continue;
        }
        const int span = 1; (void)span;
#endif

#ifdef RADTRANSFER
        /* the IR energy the gas absorbs in each sub-step is held per unsplit cell until its next cooling call */
#if defined(RT_INFRARED) && !(defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING))
        /* Fuse final Rad_Kappa[RT_FREQ_BIN_INFRARED] refresh into rt_update_driftkick so the
         * cell-invariant IR gas state and Trad cache are evaluated once per cell per sub-step. */
        CellP[i].Rad_Kappa[RT_FREQ_BIN_INFRARED] = rt_update_driftkick_and_ir_kappa(i, sub_dt * span, P, CellP);
        rt_eddington_update_calculation(i, P, CellP);
#else
        rt_update_driftkick(i, sub_dt * span, 0, P, CellP); /* kick: advance conserved variables over the sub-steps this update covers (exact absorption over the interval) */
        rt_eddington_update_calculation(i, P, CellP);
        /* update opacities — without in-sub-step cooling, gas state (Ne, HI, HeI, Z, dust-to-metals,
           T_gas) is invariant across sub-steps and only RT_FREQ_BIN_INFRARED depends on Radiation_Temperature. */
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {CellP[i].Rad_Kappa[kf] = rt_kappa(i, kf, P, CellP);}
#elif defined(RT_INFRARED)
        CellP[i].Rad_Kappa[RT_FREQ_BIN_INFRARED] = rt_kappa(i, RT_FREQ_BIN_INFRARED, P, CellP);
#endif
#endif
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
        host_walk_shadow_update_particle(i);
#endif
        /* sync Pred = conserved for the next sub-step's flux exchange */
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            CellP[i].Rad_E_gamma_Pred[kf] = CellP[i].Rad_E_gamma[kf];
#ifdef RT_EVOLVE_FLUX
            CellP[i].Rad_Flux_Pred[kf] = CellP[i].Rad_Flux[kf];
#endif
#ifdef RT_EVOLVE_INTENSITIES
            for(int ka = 0; ka < N_RT_INTENSITY_BINS; ka++)
                CellP[i].Rad_Intensity_Pred[kf][ka] = CellP[i].Rad_Intensity[kf][ka];
#endif
        }
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) for(int km=0;km<9;km++)
            CellP[i].CBE_Rad_moments_pred[kf][kb][km]=CellP[i].CBE_Rad_moments[kf][kb][km];
#ifdef RT_INFRARED
        for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) CellP[i].CBE_Rad_IR_S_pred[kb]=CellP[i].CBE_Rad_IR_S[kb];
#endif
        cbe_rad_publish_bridge(i,P,CellP);
#endif
#endif

#ifdef COSMIC_RAY_FLUID
        for(int s_cov = 0; s_cov < span; s_cov++) {   /* once per covered sub-step, each from the values the previous one left (its flux relaxation is capped per call) */
            CosmicRay_Update_DriftKick(i, sub_dt, 0, P, CellP);
            for(int kb = 0; kb < N_CR_PARTICLE_BINS; kb++) {
                CellP[i].CosmicRayEnergyPred[kb] = CellP[i].CosmicRayEnergy[kb];
                CellP[i].CosmicRayFluxPred[kb] = CellP[i].CosmicRayFlux[kb];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                for(int kAlf = 0; kAlf < 2; kAlf++) {CellP[i].CosmicRayAlfvenEnergyPred[kb][kAlf] = CellP[i].CosmicRayAlfvenEnergy[kb][kAlf];}
#endif
            }
        }
#endif
        if(prepack_kick) {hydro_substep_dev_cache_prepack_row(_a, i, &P[i], &CellP[i]);}
    }
    if(gizmo_controlled_stop_local_reason() != NULL) {g_transport_substep_flush_failed = 1;}
#ifdef TRANSPORT_SUBSTEP_KICK_INPLACE_GPU
    if(is_last && !was_hbm_active) {
        transport_substep_cache_release();
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
        transport_level_clear_strides();
#endif
    }
#endif
    hydro_substep_dev_cache_mark_cpu_kicked(n_act, prepack_kick ? n_act : 0);
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    tsub_hbm_mirror_mark_dirty_list(gizmo_sym_active_indices, n_act);
#else
    tsub_hbm_mirror_mark_dirty_list(ActiveParticleList.data(), n_act);
#endif
    gizmo_particle_storage_note_consumer_time(0, timediff(t_tsub_kick0, my_second()));
    cpu_charge(CPU_TRANSPORT_KICK, measure_time());
}


#else
extern "C" int transport_substep_geom_pool_trim_if_idle(void) {return 0;}
void transport_substep_geom_pool_release_all(void) {}
#endif // TRANSPORT_SUBCYCLE

static int g_sink_cr_injection_maybe_nonzero = 1;

void transport_substep_note_sink_cr_injection_pending(void)
{
    g_sink_cr_injection_maybe_nonzero = 1;
}

void transport_substep_set_sink_cr_injection_pending(int pending)
{
    g_sink_cr_injection_maybe_nonzero = pending ? 1 : 0;
}

int transport_substep_get_sink_cr_injection_pending(void)
{
    return g_sink_cr_injection_maybe_nonzero;
}
