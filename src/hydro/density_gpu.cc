/* density_gpu.cc — GPU-accelerated hydro evaluator via Kokkos.
 *
 * GPU translation unit (Kokkos/nvcc_wrapper). Provides hydro_evaluate_gpu()
 * — Riemann/flux loop.
 *
 * The legacy density_evaluate_gpu / density_gpu_session_* path was retired
 * when density() migrated to the runner template (hydro/density_loop.cc).
 * The legacy gradient_evaluate_gpu walker was retired when gradients moved
 * to the runner Spec contract (GradientsSpec) — gradients now live in
 * hydro/gradients_loop.{h,cc}.
 *
 * Architecture follows the cooling.cc pattern:
 *   - declarations/gpu_all_mirror.h provides static __managed__ AllDeviceMirror
 *     per TU with device-pass `#define All AllDeviceMirror` redirect
 *   - Kokkos::kokkos_malloc<GIZMO_KOKKOS_SHARED_SPACE> for device-accessible data
 *   - CPU gather → GPU kernel → CPU scatter
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

/* Standard and Kokkos headers before global_data_all_struct.h
 * (its macros may conflict with stdlib names). */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <type_traits>
#include <Kokkos_Core.hpp>

/* GPU All mirror: per-TU managed pointer to shared UVM allocation. */
#include "../declarations/gpu_all_mirror.h"

#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_functions.h"
#include "../mesh/kernel.h"
#include "../eos/eos_functions.h"
#ifdef RADTRANSFER
#include "../radiation/rt_functions.h"
#endif
#include "../declarations/multifluid_helpers.h"
#include "../mesh/neighbor_list.h"
#include "../mesh/ghost_writeback.h"
#include "../mesh/sfc_tiles.h"
#include "../mesh/sfc_tiles_functions.h"
#include "../system/gpu_particles_arena.h"
#include "gradient_functions.h"
#ifdef RADTRANSFER
#include "../radiation/rt_functions.h"
#endif
#include "hydro_structs.h"
#include "cr_shock_finder.h"
#include "../declarations/gpu_numeric_macros.h"
#include "../declarations/gpu_error_check.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "../domain/gpu_domain.h"
#ifndef HYDRO_SPH
#include "reimann.h"
#endif
/* Define xchange macro names so hydro_functions.h can reference the structs */
#define INPUT_STRUCT_NAME hydro_data_in
#define OUTPUT_STRUCT_NAME hydro_data_out
#include "hydro_functions.h"
#include "density_gpu.h"
#undef INPUT_STRUCT_NAME
#undef OUTPUT_STRUCT_NAME
#ifdef TRANSPORT_SUBCYCLE
#include "../core/transport_subcycle.h"
#endif

/* TILE_PERIODIC_X/Y/Z defined in sfc_tiles.h (included via gpu_neighbor_list.h) */

/* Per-TU init function: sets this TU's All_ptr to the shared UVM allocation */
static int g_substep_wakeup_zero_pending = 0;

/* Wave 34 (OTH-01+02+06): persistent device + pinned host wakeup staging for
 * hydro_evaluate_gpu() (TIMEBINS ints for TimeBinActive + 1 int for NeedToWakeup).
 * Eliminates 2x per-call SharedSpace hipHostMalloc/hipFree + host-fabric reads on
 * every hydro and tsub_flux1 GPU call; released on idle trim / host cache release. */
static int *g_hydro_eval_wk_dev    = nullptr;
static int *g_hydro_eval_wk_pin    = nullptr;
static int  g_hydro_eval_wk_in_use = 0;

static void hydro_eval_wk_free_unfenced(void)
{
    if(g_hydro_eval_wk_dev) {gizmo_gpu_free_device_unfenced(g_hydro_eval_wk_dev); g_hydro_eval_wk_dev = nullptr;}
    if(g_hydro_eval_wk_pin) {gizmo_gpu_free_pinned_host(g_hydro_eval_wk_pin); g_hydro_eval_wk_pin = nullptr;}
}

struct HydroEvalWkInUseGuard {
    bool active;
    HydroEvalWkInUseGuard() : active(false) {}
    void engage() {if(!active) {g_hydro_eval_wk_in_use = 1; active = true;}}
    ~HydroEvalWkInUseGuard() {if(active) {g_hydro_eval_wk_in_use = 0;}}
};

extern "C" void hydro_substep_wakeup_zero_drain_if_pending(void)
{
    if(!g_substep_wakeup_zero_pending) {return;}
    g_substep_wakeup_zero_pending = 0;
    try {
        Kokkos::DefaultExecutionSpace exec;
        exec.fence("hydro_substep_wakeup_zero_drain");
        (void)gizmo_gpu_check_last_error("hydro_substep_zero_ghost_wakeup", 0, 0);
    } catch(...) {
        gizmo_fatal_hard_exit_reviewed(90009003,
            "hydro_substep_wakeup_zero_drain_if_pending: drain fence failed",
            __FILE__, __LINE__, __FUNCTION__);
    }
}


/* ================================================================
   GPU neighbor list construction
   ================================================================
   Strategy:
   - Build tiles + BVH on CPU (recursive, serial — fine for ~100s of tiles)
   - Copy tiles, BVH, pool, active_indices to SharedSpace
   - Pass 1: Kokkos::parallel_for counting neighbors per particle
   - Exclusive prefix scan → CSR offsets
   - Pass 2: Kokkos::parallel_for filling neighbor indices
   ================================================================ */

/* Structs and build/free functions are in mesh/gpu_neighbor_list.h/.cc,
   shared with the symmetric neighbor list build in accel.cc. */
#include "../mesh/gpu_neighbor_list.h"

/* Density's spatial index is now the module-shared g_step_sidx
 * (mesh/gpu_neighbor_list.cc). */

/* gradient_evaluate_gpu retired in hydro corridor commit 7 (GradientsSpec) +
 * cleanup commit 7b. Gradients now run via the runner Spec contract — see
 * hydro/gradients_loop.{h,cc}. */

/* ================================================================
   Transport sub-step pair kernel (core/transport_subcycle.cc)
   ----------------------------------------------------------------
   substep_mode is HYDRO_PAIR_SUBSTEP_FIRST or HYDRO_PAIR_SUBSTEP_LATER
   (hydro_accumulate_neighbor). substep_vsig, when not NULL, holds one pair
   signal speed per CSR entry: the first sub-step writes it, later ones read
   it (it must then be non-NULL). Only the first sub-step raises wake-ups.
   levels: with per-cell sub-step levels, how many sub-steps each row's update
   covers (n_classes = 0: one).
   Kernel writes (host-visible, by index):
     i-side (active sources, indexed by aa->ii):
       kout[aa]                            — per-active output (flux deltas, MaxSignalVel, etc.)
     j-side (neighbors, indexed by j = neighbors[idx]):
       P_gpu[j].wakeup                     — HYDRO_ATOMIC_MAX
     (no MFV mass flux to j: the hydro pass already moved it this step)
     scalar:
       *NeedToWakeup                       — HYDRO_ATOMIC_STORE on wakeup trigger

   Sparse-scatter target: walk neighbors[0..csr_total_pairs] and scatter
   only the (deduplicated by idempotent assignment) j fields above. NEVER
   memcpy the full P/CellP arrays — those are populated host->arena once
   per arena cycle and not mutated by the hydro kernel.
   ================================================================ */

#ifdef TRANSPORT_SUBCYCLE
/* ================================================================
 * Step-scoped device cache for later transport sub-steps (s > 0):
 *  1) Frozen CSR prefix (offsets/neighbors/active) in device HBM
 *     (eliminates per-substep SharedSpace alloc/memcpy/free + XNACK reads);
 *  2) Under TRANSPORT_SUBSTEP_COMPACT_HBM (explicit M1 RT without CR),
 *     a compact device-resident cell snapshot (~312 B/cell vs ~3,336 B/cell
 *     for P+CellP) + device output buffer, eliminating all XNACK host<->GPU
 *     CellP page traffic during later sub-steps.
 * ================================================================ */
static int64_t *g_substep_dev_offsets   = nullptr;
static bool g_substep_dev_offsets_have_starts = false;
static const int64_t *g_substep_dev_pair_starts = nullptr;
static const int *g_substep_uploaded_neighbors = nullptr;
static int64_t g_substep_uploaded_pairs = 0;
static int g_substep_uploaded_sorted_rows = 0;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
static uint64_t *g_substep_level_stride = nullptr;
static uint64_t *g_substep_level_stride_alt = nullptr;
static int g_substep_level_stride_cap = 0;
static int g_substep_level_stride_cur = 0;
static uint32_t g_substep_level_generation = 0;
static char *g_substep_level_scratch = nullptr;
static size_t g_substep_level_scratch_capacity = 0;
static char *g_substep_level_stride_scratch = nullptr;
static size_t g_substep_level_stride_scratch_cap = 0;
static int *g_substep_level_host_result = nullptr;
static size_t g_substep_level_host_capacity = 0;
static std::vector<int *> g_substep_level_retired_host_results;
void transport_level_gpu_end(const int *, int64_t);
#endif
static int     *g_substep_dev_neighbors = nullptr;
static int     *g_substep_borrowed_neighbors = nullptr;

static int *transport_substep_device_neighbors()
{
    return g_substep_borrowed_neighbors ? g_substep_borrowed_neighbors : g_substep_dev_neighbors;
}
static int     *g_substep_dev_active    = nullptr;
static int *g_substep_borrowed_active = nullptr;
static int64_t *g_substep_borrowed_offsets = nullptr;

static int *transport_substep_device_active()
{
    return g_substep_borrowed_active ? g_substep_borrowed_active : g_substep_dev_active;
}

static int64_t *transport_substep_device_offsets()
{
    return g_substep_borrowed_offsets ? g_substep_borrowed_offsets : g_substep_dev_offsets;
}

static int      g_substep_dev_csr_rows  = 0;
static int64_t  g_substep_dev_csr_pairs = 0;
static int      g_substep_dev_csr_rows_cap  = 0;
static int64_t  g_substep_dev_csr_pairs_cap = 0;
static int      g_substep_dev_csr_active = 0;
#if defined(TRANSPORT_SUBSTEP_COMPACT_HBM)
static inline int tsub_check_launch_error_unfenced(const char *tag, int n);
static constexpr int transport_flux_serial_degree = 256;
static std::vector<int> g_substep_long_ids;
static int *g_substep_dev_long_ids = nullptr;
static size_t g_substep_dev_long_cap = 0;
static bool g_substep_long_ids_valid = false;
static bool g_substep_long_host_synced = false;
static bool g_substep_long_meta_pending_sync = false;
static int  g_substep_long_pending_rows = 0;
static int  g_substep_dev_long_n_bounds = 0;
static int  g_substep_dev_long_bound_rows[17] = {};
static int  g_substep_dev_long_bound_cnt[17] = {};
static int *g_substep_dev_long_meta = nullptr;
static int *g_substep_pin_long_meta = nullptr;

static void hydro_substep_long_finalize_meta(bool already_fenced, bool error_already_checked = false)
{
    if(!g_substep_long_meta_pending_sync) {return;}
    g_substep_long_meta_pending_sync = false;
    bool ok = true;
    if(!already_fenced) {
        try {
            Kokkos::DefaultExecutionSpace().fence("tsub_long_rows_meta_fence");
        } catch(...) {
            ok = false;
        }
    }
    if(ok && !error_already_checked && gizmo_gpu_check_last_error("tsub_long_rows_scan", g_substep_long_pending_rows, 0)) {
        ok = false;
    }
    if(!ok || !g_substep_pin_long_meta || g_substep_dev_long_n_bounds <= 0) {
        g_substep_long_ids_valid = false;
        g_substep_long_host_synced = false;
        g_substep_dev_long_n_bounds = 0;
        return;
    }
    for(int bk = 0; bk < g_substep_dev_long_n_bounds; ++bk) {
        g_substep_dev_long_bound_cnt[bk] = g_substep_pin_long_meta[bk];
    }
    const int n_long = g_substep_dev_long_bound_cnt[g_substep_dev_long_n_bounds - 1];
    g_substep_long_host_synced = (n_long == 0);
}

static int hydro_substep_long_find_bound_cnt(int n_act)
{
    hydro_substep_long_finalize_meta(false);
    for(int bk = 0; bk < g_substep_dev_long_n_bounds; ++bk) {
        if(g_substep_dev_long_bound_rows[bk] == n_act) {return g_substep_dev_long_bound_cnt[bk];}
    }
    return -1;
}

static bool hydro_substep_long_ensure_host(void)
{
    hydro_substep_long_finalize_meta(false);
    if(!g_substep_long_ids_valid) {return false;}
    if(g_substep_long_host_synced) {return true;}
    const int n_total = (g_substep_dev_long_n_bounds > 0)
        ? g_substep_dev_long_bound_cnt[g_substep_dev_long_n_bounds - 1] : 0;
    try {
        g_substep_long_ids.resize((size_t)n_total);
    } catch(const std::bad_alloc &) {
        return false;
    }
    if(n_total > 0) {
        if(!g_substep_dev_long_ids || !gizmo_gpu_copy_from_device_staged(
               g_substep_long_ids.data(), g_substep_dev_long_ids, (size_t)n_total * sizeof(int))) {
            g_substep_long_ids.clear();
            return false;
        }
    }
    g_substep_long_host_synced = true;
    return true;
}

bool hydro_substep_long_row_ids_valid(int n_act)
{
    hydro_substep_long_finalize_meta(false);
    return g_substep_long_ids_valid && n_act >= 0 && n_act <= g_substep_dev_csr_rows;
}

const std::vector<int> *hydro_substep_long_row_ids(int n_act)
{
    hydro_substep_long_finalize_meta(false);
    if(!g_substep_long_ids_valid || n_act < 0 || n_act > g_substep_dev_csr_rows) {return nullptr;}
    return hydro_substep_long_ensure_host() ? &g_substep_long_ids : nullptr;
}

const int *hydro_substep_long_row_ids_device(int n_act, int *count_out)
{
    if(count_out) {*count_out = 0;}
    hydro_substep_long_finalize_meta(false);
    if(!g_substep_long_ids_valid || n_act <= 0 || n_act > g_substep_dev_csr_rows) {
        return nullptr;
    }
    int cnt = hydro_substep_long_find_bound_cnt(n_act);
    if(cnt < 0) {
        if(!hydro_substep_long_ensure_host()) {return nullptr;}
        cnt = (int)(std::lower_bound(g_substep_long_ids.begin(), g_substep_long_ids.end(), n_act)
                    - g_substep_long_ids.begin());
    }
    if(count_out) {*count_out = cnt;}
    return (cnt > 0 && g_substep_dev_long_ids) ? g_substep_dev_long_ids : nullptr;
}

TransportLongRowSlice hydro_substep_long_row_slice(const std::vector<int> &long_ids,
                                                   const int *device_ids, int n_act)
{
    const int host_count = (int)(std::lower_bound(long_ids.begin(), long_ids.end(), n_act) - long_ids.begin());
    return {device_ids, host_count};
}

static TransportLongRowSlice hydro_substep_prefix_long_rows(int n_act)
{
    if(!hydro_substep_long_row_ids_valid(n_act)) {return {};}
    if(n_act <= 0) {return {nullptr, 0};}
    int cnt = hydro_substep_long_find_bound_cnt(n_act);
    if(cnt >= 0) {return {cnt > 0 ? g_substep_dev_long_ids : nullptr, cnt};}
    const auto *ids = hydro_substep_long_row_ids(n_act);
    return ids ? hydro_substep_long_row_slice(*ids, g_substep_dev_long_ids, n_act) : TransportLongRowSlice{};
}
#endif

static int      g_substep_dev_pool_acquiring = 0;
static int     *g_tsub_subseq_buf_dev   = nullptr;
static size_t   g_tsub_subseq_buf_cap   = 0;
static int     *g_tsub_subseq_flag_dev  = nullptr;
static int     *g_tsub_subseq_flag_pin  = nullptr;
static int      g_tsub_subseq_in_use    = 0;
static constexpr size_t GIZMO_TSUB_SUBSEQ_RETAIN_CAP_BYTES = 8ULL * 1024ULL * 1024ULL;

static void tsub_subseq_scratch_free_unfenced(void)
{
    if(g_tsub_subseq_buf_dev)  {gizmo_gpu_free_device_unfenced(g_tsub_subseq_buf_dev); g_tsub_subseq_buf_dev = nullptr;}
    g_tsub_subseq_buf_cap = 0;
    if(g_tsub_subseq_flag_dev) {gizmo_gpu_free_device_unfenced(g_tsub_subseq_flag_dev); g_tsub_subseq_flag_dev = nullptr;}
    if(g_tsub_subseq_flag_pin) {gizmo_gpu_free_pinned_host(g_tsub_subseq_flag_pin); g_tsub_subseq_flag_pin = nullptr;}
}

static bool tsub_subseq_ensure_flag(void)
{
    if(!g_tsub_subseq_flag_dev) {
        g_tsub_subseq_flag_dev = (int *) gizmo_gpu_alloc_device(sizeof(int), "tsub_subseq_flag_dev");
        if(!g_tsub_subseq_flag_dev) {return false;}
    }
    if(!g_tsub_subseq_flag_pin) {
        g_tsub_subseq_flag_pin = (int *) gizmo_gpu_alloc_pinned_host(sizeof(int), "tsub_subseq_flag_pin");
        if(!g_tsub_subseq_flag_pin) {return false;}
    }
    return true;
}

static constexpr size_t GIZMO_SUBSTEP_CSR_RETAIN_CAP_BYTES = 512ULL * 1024ULL * 1024ULL;
static std::string g_substep_dev_cache_release_lbl;
static std::string g_substep_release_recover_lbl;

#if defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(TRANSPORT_SUBCYCLE)
struct TsubGradRowSplitCache {
    uint64_t epoch = 0;
    int num_local = -1;
    int num_ghosts = -1;
    int n_full = 0;
    int cached_prefix = -1;
    int cached_n_int = 0;
    int cached_n_bnd = 0;
    const int64_t *offsets_ptr = nullptr;
    const int64_t *pair_starts_ptr = nullptr;
    const int *neighbors_ptr = nullptr;
    unsigned char *d_has_ghost = nullptr;
    int *d_int_scan = nullptr;
    int *d_int_rows = nullptr;
    int *d_bnd_rows = nullptr;
    int cap = 0;

    void invalidate() {
        epoch = 0;
        n_full = 0;
        cached_prefix = -1;
        cached_n_int = 0;
        cached_n_bnd = 0;
        offsets_ptr = nullptr;
        pair_starts_ptr = nullptr;
        neighbors_ptr = nullptr;
    }

    void free_unfenced() {
        if(d_has_ghost) {gizmo_gpu_free_device_unfenced(d_has_ghost); d_has_ghost = nullptr;}
        if(d_int_scan)  {gizmo_gpu_free_device_unfenced(d_int_scan);  d_int_scan  = nullptr;}
        if(d_int_rows)  {gizmo_gpu_free_device_unfenced(d_int_rows);  d_int_rows  = nullptr;}
        if(d_bnd_rows)  {gizmo_gpu_free_device_unfenced(d_bnd_rows);  d_bnd_rows  = nullptr;}
        cap = 0;
        invalidate();
    }
};
static TsubGradRowSplitCache g_tsub_grad_row_split;
static int g_tsub_grad_row_split_in_use = 0;
struct TsubGradRowSplitInUseGuard {
    int *flag;
    explicit TsubGradRowSplitInUseGuard(int *f) : flag(f) { ++(*flag); }
    ~TsubGradRowSplitInUseGuard() { --(*flag); }
};
#endif

static bool hydro_substep_dev_csr_has_storage(void)
{
    return g_substep_dev_offsets || g_substep_dev_neighbors || g_substep_dev_active
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
        || g_substep_dev_long_ids
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
        || g_substep_level_stride || g_substep_level_scratch || g_substep_level_stride_scratch
#endif
#if defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(TRANSPORT_SUBCYCLE)
        || (g_tsub_grad_row_split.d_has_ghost != nullptr && g_tsub_grad_row_split_in_use == 0)
#endif
        ;
}

static size_t hydro_substep_dev_csr_pool_bytes(void)
{
    size_t b = 0;
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    b += g_substep_dev_long_cap * sizeof(int);
#endif
    if(g_substep_dev_offsets) {
        b += ((1u + g_substep_dev_offsets_have_starts) * (size_t)g_substep_dev_csr_rows_cap + 1u) * sizeof(int64_t);
    }
    if(g_substep_dev_neighbors) {b += (size_t)((g_substep_dev_csr_pairs_cap > 0) ? g_substep_dev_csr_pairs_cap : 1) * sizeof(int);}
    if(g_substep_dev_active)    {b += (size_t)g_substep_dev_csr_rows_cap * sizeof(int);}
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    b += (size_t)g_substep_level_stride_cap * sizeof(uint64_t);
    b += (size_t)g_substep_level_stride_cap * sizeof(uint64_t);
    b += g_substep_level_scratch_capacity;
    b += g_substep_level_stride_scratch_cap;
#endif
#if defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(TRANSPORT_SUBCYCLE)
    if(g_tsub_grad_row_split.d_has_ghost != nullptr) {
        b += (size_t)g_tsub_grad_row_split.cap * (sizeof(unsigned char) + 3u * sizeof(int));
    }
#endif
    return b;
}

#if defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(TRANSPORT_SUBCYCLE)

void transport_substep_async_note_fenced(void);

[[maybe_unused]] static bool tsub_grad_row_split_prepare(const Kokkos::DefaultExecutionSpace &exec,
                                        int num_active, int n_full_avail,
                                        const int64_t *offsets, const int64_t *pair_starts,
                                        const int *neighbors,
                                        const int **d_int_out, int *n_int_out,
                                        const int **d_bnd_out, int *n_bnd_out,
                                        const unsigned char **d_has_ghost_out)
{
    *d_int_out = nullptr; *n_int_out = num_active;
    *d_bnd_out = nullptr; *n_bnd_out = 0;
    *d_has_ghost_out = nullptr;
    if(num_active <= 0) {return true;}
    const int num_ghosts = ghost_get_num_ghosts();
    const int num_local  = ghost_get_num_local();
    if(num_ghosts <= 0) {return true;}
    const uint64_t cur_epoch = ghost_provenance_epoch();
    if(cur_epoch == 0 || num_local <= 0) {return false;}

    auto &sc = g_tsub_grad_row_split;
    const int n_full = (n_full_avail >= num_active) ? n_full_avail : num_active;
    bool topo_match = (sc.epoch == cur_epoch && sc.num_local == num_local
                       && sc.num_ghosts == num_ghosts && sc.n_full >= num_active
                       && sc.offsets_ptr == offsets && sc.pair_starts_ptr == pair_starts
                       && sc.neighbors_ptr == neighbors && sc.d_has_ghost != nullptr);
    /* For small/medium active sets (< 2048 rows), skip the blocking parallel_scan + fence +
     * scatter completely and return d_has_ghost directly for zero-fence predicated interior/boundary
     * passes. Classify runs once per topology (0 fences). */
    constexpr int kPredicatedRowThreshold = 2048;
    if(topo_match && num_active < kPredicatedRowThreshold) {
        *d_has_ghost_out = sc.d_has_ghost;
        *n_int_out = num_active;
        *n_bnd_out = num_active;
        return true;
    }
    if(topo_match && sc.cached_prefix == num_active) {
        const bool need_ind = (sc.cached_n_int > 0 && sc.cached_n_bnd > 0);
        *d_int_out = need_ind ? sc.d_int_rows : nullptr; *n_int_out = sc.cached_n_int;
        *d_bnd_out = need_ind ? sc.d_bnd_rows : nullptr; *n_bnd_out = sc.cached_n_bnd;
        return true;
    }

    if(sc.cap < n_full) {
        const int new_cap = n_full + n_full / 4 + 256;
        const size_t bytes = (size_t)new_cap * (sizeof(unsigned char) + 3u * sizeof(int));
        if(!gizmo_device_has_room(bytes + (16ULL << 20), 0.1)) {return false;}
        if(sc.cap > 0) {
            exec.fence("tsub_grad_row_split_grow");
            transport_substep_async_note_fenced();
            sc.free_unfenced();
        }
        topo_match = false;
        sc.d_has_ghost = (unsigned char *)gizmo_gpu_alloc_device((size_t)new_cap * sizeof(unsigned char), "tsub_grad_has_gh");
        sc.d_int_scan  = (int *)gizmo_gpu_alloc_device((size_t)new_cap * sizeof(int), "tsub_grad_int_scan");
        sc.d_int_rows  = (int *)gizmo_gpu_alloc_device((size_t)new_cap * sizeof(int), "tsub_grad_int_rows");
        sc.d_bnd_rows  = (int *)gizmo_gpu_alloc_device((size_t)new_cap * sizeof(int), "tsub_grad_bnd_rows");
        if(!sc.d_has_ghost || !sc.d_int_scan || !sc.d_int_rows || !sc.d_bnd_rows) {
            sc.free_unfenced();
            return false;
        }
        sc.cap = new_cap;
    }

    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        unsigned char *d_hg = sc.d_has_ghost;
        int *d_scan = sc.d_int_scan;
        int *d_ir   = sc.d_int_rows;
        int *d_br   = sc.d_bnd_rows;
        if(!topo_match) {
            Kokkos::parallel_for("tsub_grad_classify_rows",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_full),
                KOKKOS_LAMBDA(const int aa) {
                    const int64_t row_beg = offsets[aa];
                    const int64_t row_end = offsets[aa + 1];
                    const int64_t pair_shift = pair_starts ? (pair_starts[aa] - row_beg) : 0;
                    unsigned char has_g = 0u;
                    for(int64_t idx = row_beg; idx < row_end; idx++) {
                        if(neighbors[idx + pair_shift] >= num_local) {has_g = 1u; break;}
                    }
                    d_hg[aa] = has_g;
                });
            sc.epoch = cur_epoch;
            sc.num_local = num_local;
            sc.num_ghosts = num_ghosts;
            sc.n_full = n_full;
            sc.offsets_ptr = offsets;
            sc.pair_starts_ptr = pair_starts;
            sc.neighbors_ptr = neighbors;
            sc.cached_prefix = -1;
        }

        if(num_active < kPredicatedRowThreshold) {
            if(gizmo_gpu_check_launch_error("tsub_grad_classify_rows", n_full) != 0) {
                sc.invalidate();
                return false;
            }
            *d_has_ghost_out = d_hg;
            *n_int_out = num_active;
            *n_bnd_out = num_active;
            return true;
        }

        int n_int = 0;
        Kokkos::parallel_scan("tsub_grad_prefix_int",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, num_active),
            KOKKOS_LAMBDA(const int aa, int &acc, const bool final) {
                const int is_int = (d_hg[aa] == 0u) ? 1 : 0;
                if(final) {d_scan[aa] = acc;}
                acc += is_int;
            }, n_int);
        exec.fence("tsub_grad_row_split_scan");
        if(gizmo_gpu_check_last_error("tsub_grad_row_split_scan", num_active) != 0) {
            sc.invalidate();
            return false;
        }
        const int n_bnd = num_active - n_int;
        if(n_int > 0 && n_bnd > 0) {
            Kokkos::parallel_for("tsub_grad_scatter_rows",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, num_active),
                KOKKOS_LAMBDA(const int aa) {
                    const int int_pos = d_scan[aa];
                    if(d_hg[aa] == 0u) {d_ir[int_pos] = aa;}
                    else {d_br[aa - int_pos] = aa;}
                });
        }
        sc.cached_prefix = num_active;
        sc.cached_n_int  = n_int;
        sc.cached_n_bnd  = n_bnd;
        const bool need_ind = (n_int > 0 && n_bnd > 0);
        *d_int_out = need_ind ? d_ir : nullptr; *n_int_out = n_int;
        *d_bnd_out = need_ind ? d_br : nullptr; *n_bnd_out = n_bnd;
        return true;
    } catch(...) {
        try {exec.fence("tsub_grad_row_split_err");} catch(...) {}
        sc.invalidate();
        return false;
    }
}
#endif

void hydro_substep_dev_cache_clear_uploaded_csr(void)
{
#if defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(TRANSPORT_SUBCYCLE)
    g_tsub_grad_row_split.invalidate();
#endif
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    if(g_substep_long_meta_pending_sync) {hydro_substep_long_finalize_meta(false);}
    g_substep_long_ids_valid = false;
    g_substep_long_host_synced = false;
    g_substep_dev_long_n_bounds = 0;
#endif
    g_substep_dev_pair_starts = nullptr;
    g_substep_borrowed_neighbors = nullptr;
    g_substep_borrowed_active = nullptr;
    g_substep_borrowed_offsets = nullptr;
    g_substep_uploaded_neighbors = nullptr;
    g_substep_uploaded_pairs = 0;
    g_substep_uploaded_sorted_rows = 0;
}

static void hydro_substep_dev_csr_free_unfenced(void)
{
#if defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(TRANSPORT_SUBCYCLE)
    if(g_tsub_grad_row_split_in_use == 0) {g_tsub_grad_row_split.free_unfenced();}
#endif
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    if(g_substep_dev_long_ids)  {gizmo_gpu_free_device_unfenced(g_substep_dev_long_ids);  g_substep_dev_long_ids = nullptr;}
    if(g_substep_dev_long_meta) {gizmo_gpu_free_device_unfenced(g_substep_dev_long_meta); g_substep_dev_long_meta = nullptr;}
    if(g_substep_pin_long_meta) {gizmo_gpu_free_pinned_host(g_substep_pin_long_meta);     g_substep_pin_long_meta = nullptr;}
    g_substep_dev_long_cap = 0;
    g_substep_dev_long_n_bounds = 0;
    g_substep_long_host_synced = false;
    std::vector<int>().swap(g_substep_long_ids);
#endif
    if(g_substep_dev_active)    {gizmo_gpu_free_device_unfenced(g_substep_dev_active);    g_substep_dev_active = nullptr;}
    if(g_substep_dev_neighbors) {gizmo_gpu_free_device_unfenced(g_substep_dev_neighbors); g_substep_dev_neighbors = nullptr;}
    if(g_substep_dev_offsets)   {gizmo_gpu_free_device_unfenced(g_substep_dev_offsets);   g_substep_dev_offsets = nullptr;}
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    if(g_substep_level_stride) {gizmo_gpu_free_device_unfenced(g_substep_level_stride);}
    if(g_substep_level_stride_alt) {gizmo_gpu_free_device_unfenced(g_substep_level_stride_alt);}
    if(g_substep_level_scratch) {gizmo_gpu_free_device_unfenced(g_substep_level_scratch);}
    if(g_substep_level_stride_scratch) {gizmo_gpu_free_device_unfenced(g_substep_level_stride_scratch);}
    g_substep_level_scratch = nullptr;
    g_substep_level_scratch_capacity = 0;
    g_substep_level_stride_scratch = nullptr;
    g_substep_level_stride_scratch_cap = 0;
    g_substep_level_stride = nullptr;
    g_substep_level_stride_alt = nullptr;
    g_substep_level_stride_cap = 0;
    g_substep_level_stride_cur = 0;
    g_substep_level_generation = 0;
#endif
    g_substep_dev_offsets_have_starts = false;
    hydro_substep_dev_cache_clear_uploaded_csr();
    g_substep_dev_csr_rows      = 0;
    g_substep_dev_csr_pairs     = 0;
    g_substep_dev_csr_rows_cap  = 0;
    g_substep_dev_csr_pairs_cap = 0;
    g_substep_dev_csr_active    = 0;
}

/* Fence before publishing or freeing transport device buffers: if the first fence
 * throws, establish device completion with a pre-allocated recovery
 * fence and request a controlled stop rather than hard-exiting one rank prematurely.
 * Only hard-exit if the recovery fence itself fails to establish device completion. */
static void hydro_substep_release_fence_checked(const std::string &fence_lbl, const char *site,
                                                bool default_stream_only = false)
{
    try {
        if(default_stream_only) {Kokkos::DefaultExecutionSpace().fence(fence_lbl);}
        else {Kokkos::fence(fence_lbl);}
    } catch(const std::exception &e) {
        try {
            Kokkos::fence(g_substep_release_recover_lbl);
        } catch(const std::exception &re) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "%s: recovery fence failed: %s", site, re.what());
            gizmo_fatal_hard_exit_reviewed(90009004, fmsg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009004, "hydro_substep_release_fence_checked: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        char fmsg[256];
        snprintf(fmsg, sizeof(fmsg), "%s: device fence failed: %s", site, e.what());
        gizmo_request_controlled_stop(90009004, fmsg, __FILE__, __LINE__, __FUNCTION__);
    } catch(...) {
        try {
            Kokkos::fence(g_substep_release_recover_lbl);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009004, "hydro_substep_release_fence_checked: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        char fmsg[256];
        snprintf(fmsg, sizeof(fmsg), "%s: device fence failed", site);
        gizmo_request_controlled_stop(90009004, fmsg, __FILE__, __LINE__, __FUNCTION__);
    }
}

#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
#if !defined(TRANSPORT_SUBCYCLE_COOLING) && !defined(CBE_INTEGRATOR_RADIATION) && !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && defined(RT_INFRARED)
#define TRANSPORT_SUBSTEP_DYN_IR_KAPPA_ONLY 1
#endif
struct transport_substep_cell_dyn {
    int slot;
    MyDouble Rad_E_gamma_Pred[N_RT_FREQ_BINS];
    Vec3<MyDouble> Rad_Flux_Pred[N_RT_FREQ_BINS];
#ifdef TRANSPORT_SUBSTEP_DYN_IR_KAPPA_ONLY
    MyDouble Rad_Kappa_IR;
#else
    MyDouble Rad_Kappa[N_RT_FREQ_BINS];
#endif
#ifdef RT_FLUXLIMITER
    MyFloat Rad_Flux_Limiter[N_RT_FREQ_BINS];
#endif
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    SymmetricTensor2<MyDouble> ET[N_RT_FREQ_BINS];
#endif
#ifdef RT_INFRARED
    MyDouble Radiation_Temperature;
#endif
};

static struct transport_substep_cell_compact *g_substep_dev_cells = nullptr;
static int g_substep_dev_cells_cap = 0;
static struct transport_substep_cell_compact *g_substep_host_full = nullptr;
static int g_substep_host_full_cap = 0;
static struct transport_substep_cell_dyn     *g_substep_dev_dyn   = nullptr;
static struct transport_substep_cell_dyn     *g_substep_host_dyn  = nullptr;
static int g_substep_dev_cells_slots  = 0;
static int g_substep_dev_dyn_cap      = 0;
static int g_substep_dev_dyn_alloc_cap = 0;
static int g_substep_host_dyn_cap     = 0;
static int g_substep_dev_cells_packed = 0;
static int g_substep_dev_cells_active = 0;
#ifdef TRANSPORT_SUBSTEP_KICK_COMPACT_HBM
static const struct transport_substep_kick_ghost_export *g_substep_pending_pub_buf = nullptr;
static int g_substep_pending_pub_count = 0;
static int g_substep_pending_pub_slots = 0;

void hydro_substep_dev_cache_set_pending_boundary_publish(
    const struct transport_substep_kick_ghost_export *buf, int count, int slots)
{
    g_substep_pending_pub_buf = (buf && count > 0) ? buf : nullptr;
    g_substep_pending_pub_count = (buf && count > 0) ? count : 0;
    g_substep_pending_pub_slots = (buf && count > 0) ? slots : 0;
}

void hydro_substep_dev_cache_clear_pending_boundary_publish(void)
{
    g_substep_pending_pub_buf = nullptr;
    g_substep_pending_pub_count = 0;
    g_substep_pending_pub_slots = 0;
}

void hydro_substep_dev_cache_flush_pending_boundary_publish(const Kokkos::DefaultExecutionSpace &exec)
{
    const struct transport_substep_kick_ghost_export *kpub = g_substep_pending_pub_buf;
    const int n_pub = g_substep_pending_pub_count;
    const int pub_slots = g_substep_pending_pub_slots;
    hydro_substep_dev_cache_clear_pending_boundary_publish();
    if(!kpub || n_pub <= 0 || !g_substep_dev_cells || pub_slots <= 0) {return;}
    struct transport_substep_cell_compact *kcells = g_substep_dev_cells;
    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<256, 2>> pol(exec, 0, n_pub);
    Kokkos::parallel_for("transport_substep_kick_publish_slice", pol, KOKKOS_LAMBDA(int q_idx) {
        const struct transport_substep_kick_ghost_export &src = kpub[q_idx];
        if(src.cell_idx >= 0 && src.cell_idx < pub_slots) {
            struct transport_substep_cell_compact &dst = kcells[src.cell_idx];
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                dst.Rad_E_gamma_Pred[kf] = src.Rad_E_gamma_Pred[kf];
                dst.Rad_Flux_Pred[kf]    = src.Rad_Flux_Pred[kf];
            }
            dst.Rad_Kappa[RT_FREQ_BIN_INFRARED] = src.Rad_Kappa_IR;
            dst.Radiation_Temperature           = src.Radiation_Temperature;
        }
    });
}
#endif
static int g_substep_allow_later_full_pack = 0;
static int g_substep_has_later_rows   = 0;
static int g_substep_dirty_prefix_max = 0;
static int g_substep_prepacked_act_rows = 0;
static int g_substep_ghost_sync_all   = 0;
static int g_substep_direct_ghost_recv_en = 0;
/* While g_substep_host_ghosts_stale == 1, g_substep_dev_cells holds the authoritative ghost
 * radiation state and host CellP[ghost] is stale; any host-driven unpack or sync_cells fallback
 * MUST first call hydro_substep_dev_cache_flush_ghosts_to_host() before reading/merging CellP. */
static int g_substep_ghost_direct_synced  = 0;
static int g_substep_host_ghosts_stale    = 0;
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
struct transport_substep_ghost_wire_dyn {
    int slot;
    MyFloat Rad_E_gamma_Pred[N_RT_FREQ_BINS];
    Vec3<MyFloat> Rad_Flux_Pred[N_RT_FREQ_BINS];
    MyFloat Rad_Kappa_IR;
    MyFloat Radiation_Temperature;
};
static_assert(sizeof(struct transport_substep_ghost_wire_dyn) <= sizeof(struct transport_substep_cell_dyn),
              "transport_substep_ghost_wire_dyn must fit inside g_substep_dev_dyn/host_dyn slots");
/* Open-addressed sparse set of unique ghost slots written by direct GPU unpack since the
 * last flush/pack: O(1) amortized insert with geometric growth, zero duplicates across
 * sub-steps, and zero O(NumPart)/full-halo allocation on tiny-N steps or fallback flush. */
struct SubstepDirectDirtySet {
    std::vector<int> slots;
    std::vector<uint32_t> buckets; /* occupied bucket index in ht for each inserted slot */
    std::vector<int> ht; /* power-of-2 table, -1 = empty */
    void clear() {
        for(uint32_t b : buckets) {ht[b] = -1;}
        slots.clear();
        buckets.clear();
    }
    void release() {
        std::vector<int>().swap(slots);
        std::vector<uint32_t>().swap(buckets);
        std::vector<int>().swap(ht);
    }
    void reserve_for(size_t add_n) {
        const size_t need = slots.size() + add_n;
        if(need == 0) {return;}
        if(need > slots.capacity()) {
            const size_t dbl = slots.capacity() * (size_t)2;
            const size_t cap = std::max(need, std::max((size_t)64, dbl));
            slots.reserve(cap);
        }
        if(need > buckets.capacity()) {
            const size_t dbl = buckets.capacity() * (size_t)2;
            const size_t cap = std::max(need, std::max((size_t)64, dbl));
            buckets.reserve(cap);
        }
        if(need * 2ULL > ht.size()) {
            size_t new_cap = ht.empty() ? 128ULL : (ht.size() * 2ULL);
            while(new_cap < need * 2ULL) {new_cap <<= 1;}
            std::vector<int> new_ht(new_cap, -1);
            const uint32_t mask = (uint32_t)(new_cap - 1);
            for(size_t i = 0; i < slots.size(); i++) {
                const int s = slots[i];
                uint32_t idx = gizmo_hash_slot_u32(s) & mask;
                while(new_ht[idx] != -1) {idx = (idx + 1u) & mask;}
                new_ht[idx] = s;
                buckets[i] = idx;
            }
            ht.swap(new_ht);
        }
    }
    void insert_unchecked(int s) {
        const uint32_t mask = (uint32_t)(ht.size() - 1);
        uint32_t idx = gizmo_hash_slot_u32(s) & mask;
        while(ht[idx] != -1) {
            if(ht[idx] == s) {return;}
            idx = (idx + 1u) & mask;
        }
        ht[idx] = s;
        slots.push_back(s);
        buckets.push_back(idx);
    }
};
static SubstepDirectDirtySet g_substep_direct_dirty_slots;
static uint16_t g_substep_direct_dirty_class_mask = 0u;
static bool g_substep_direct_dirty_all_ghosts = false;
#endif
static std::vector<int> g_substep_ghost_idx_buf;
static std::vector<int> g_substep_touched_slots;
static std::vector<int> g_substep_touched_ghosts;
static std::vector<int> g_substep_touch_ht;
static uint32_t g_substep_touch_ht_mask  = 0u;
static uint32_t g_substep_touch_ht_probe = 0u;
static int g_substep_touch_active     = 0;
static struct transport_substep_out *g_substep_dev_out  = nullptr;
static struct transport_substep_out *g_substep_host_out = nullptr;
static int g_substep_dev_out_rows = 0;
static int g_substep_dev_out_alloc_cap = 0;
static int g_substep_host_out_cap = 0;
static int g_substep_host_out_pinned = 0;
static int g_substep_host_dyn_pinned = 0;
static int g_substep_host_dyn_inflight = 0;
static int g_substep_dev_recv_inflight = 0;
static int g_substep_dev_out_inflight = 0;
static int g_substep_defer_out_dl    = 0;
static std::string g_substep_cells_release_lbl;
static const std::string g_substep_cached_kernel_lbl("hydro_substep_cached_compact_kernel");
static const std::string g_substep_cached_long_lbl("hydro_substep_cached_compact_kernel_long_rows");

#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
static const std::string g_substep_first_long_lbl("hydro_substep_first_compact_kernel_long_rows");
#endif
static const std::string g_substep_cached_fence_lbl("hydro_substep_cached_compact_fence");
static const std::string g_substep_out_dl_lbl("hydro_substep_out_dl");
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
extern int  transport_substep_kick_hbm_is_active(void);
extern void transport_substep_kick_hbm_copy_warn_async(const Kokkos::DefaultExecutionSpace * = nullptr);
extern int  transport_substep_kick_hbm_check_warn_fenced(void);
static std::string g_substep_flush_gh_err_lbl;
static std::string g_substep_flush_gh_reuse_lbl;
static std::string g_substep_flush_gh_dl_lbl;
static std::string g_substep_direct_gh_reuse_lbl;
static std::string g_substep_direct_gh_err_lbl;
static std::string g_substep_pack_gh_dev_lbl;
static std::string g_substep_pack_gh_dev_fence_lbl;
static std::string g_substep_unpack_gh_dev_lbl;
static std::string g_substep_drain_gh_dev_lbl;
static int g_substep_direct_gh_labels_ready = 0;
#endif
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
static std::string g_substep_first_geom_release_lbl;
static std::string g_substep_first_wk_kernel_lbl;
static std::string g_substep_first_wk_fence_lbl;
static struct transport_substep_cell_geom *g_substep_dev_geom_cells = nullptr;
static int g_substep_dev_geom_cap = 0;
static struct transport_substep_cell_geom *g_substep_host_geom = nullptr;
static int g_substep_host_geom_cap = 0;
static int g_substep_first_geom_active = 0;
static int g_substep_first_geom_inflight = 0;
static int g_substep_first_sparse_only = 0;
static int g_substep_first_any_inactive_local = 0;
static int g_substep_first_kick_rows = 0;
static int *g_substep_first_hash_d = nullptr;
static int  g_substep_first_hash_cap = 0;
static int *g_substep_first_summary_d = nullptr;
static int  g_substep_first_summary_cap = 0;
static int *g_substep_first_meta_pin = nullptr;
static int  g_substep_first_scratch_in_use = 0;
static int  g_substep_touched_ghosts_dev_pending = 0;
static int  g_substep_touched_ghosts_dev_count = 0;

static void hydro_substep_invalidate_pending_touched_ghosts(bool force_sync_all)
{
    if(g_substep_touched_ghosts_dev_pending) {
        g_substep_touched_ghosts_dev_pending = 0;
        g_substep_touched_ghosts_dev_count = 0;
        g_substep_touch_active = 0;
        if(force_sync_all) {g_substep_ghost_sync_all = 1;}
    } else {
        g_substep_touched_ghosts_dev_count = 0;
    }
}

static size_t hydro_substep_first_scratch_dev_bytes(void)
{
    return (size_t)g_substep_first_hash_cap * sizeof(int)
         + (size_t)g_substep_first_summary_cap * sizeof(int);
}

static void hydro_substep_first_scratch_free_unfenced(void)
{
    if(g_substep_first_scratch_in_use != 0) {return;}
    hydro_substep_invalidate_pending_touched_ghosts(/*force_sync_all=*/true);
    if(g_substep_first_hash_d) {
        gizmo_gpu_free_device_unfenced(g_substep_first_hash_d);
        g_substep_first_hash_d = nullptr;
        g_substep_first_hash_cap = 0;
    }
    if(g_substep_first_summary_d) {
        gizmo_gpu_free_device_unfenced(g_substep_first_summary_d);
        g_substep_first_summary_d = nullptr;
        g_substep_first_summary_cap = 0;
    }
    if(g_substep_first_meta_pin) {
        gizmo_gpu_free_pinned_host(g_substep_first_meta_pin);
        g_substep_first_meta_pin = nullptr;
    }
}
static int g_substep_first_kick_flags = 0;
static int g_substep_first_wakeup_live = 0;
static int g_substep_first_wakeup_inflight = 0;
static unsigned char *g_substep_first_row_wakeup = nullptr;
static int g_substep_first_row_wakeup_cap = 0;
static int *g_substep_first_any_wakeup = nullptr;
static int *g_substep_first_wk_rows = nullptr;
static int g_substep_first_wk_rows_cap = 0;
// Element zero carries the wakeup vote/count. The rest serves the small host pass.
static constexpr int g_substep_host_wakeup_limit = 1024;
static int *g_substep_first_host_any_wakeup = nullptr;
static int g_substep_first_host_any_wakeup_pinned = 0;
static unsigned char *g_substep_first_host_row_wakeup = nullptr;
static int g_substep_first_host_row_wakeup_cap = 0;
static int g_substep_first_host_row_wakeup_pinned = 0;
static constexpr size_t GIZMO_SUBSTEP_WAKEUP_RETAIN_CAP_BYTES = 16ULL * 1024ULL * 1024ULL;
#endif

static KOKKOS_INLINE_FUNCTION void pack_substep_cell_dyn(struct transport_substep_cell_dyn &dst, const struct gas_cell_data &c)
{
    for(int k = 0; k < N_RT_FREQ_BINS; k++) {
        dst.Rad_E_gamma_Pred[k] = c.Rad_E_gamma_Pred[k];
        dst.Rad_Flux_Pred[k]    = c.Rad_Flux_Pred[k];
#ifndef TRANSPORT_SUBSTEP_DYN_IR_KAPPA_ONLY
        dst.Rad_Kappa[k]        = c.Rad_Kappa[k];
#endif
#ifdef RT_FLUXLIMITER
        dst.Rad_Flux_Limiter[k] = c.Rad_Flux_Limiter[k];
#endif
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        dst.ET[k]               = c.ET[k];
#endif
    }
#ifdef TRANSPORT_SUBSTEP_DYN_IR_KAPPA_ONLY
    dst.Rad_Kappa_IR = c.Rad_Kappa[RT_FREQ_BIN_INFRARED];
#endif
#ifdef RT_INFRARED
    dst.Radiation_Temperature = c.Radiation_Temperature;
#endif
}

static KOKKOS_INLINE_FUNCTION void pack_substep_cell_dyn_into_compact(struct transport_substep_cell_compact &dst, const struct gas_cell_data &c)
{
    for(int k = 0; k < N_RT_FREQ_BINS; k++) {
        dst.Rad_E_gamma_Pred[k] = c.Rad_E_gamma_Pred[k];
        dst.Rad_Flux_Pred[k]    = c.Rad_Flux_Pred[k];
#ifndef TRANSPORT_SUBSTEP_DYN_IR_KAPPA_ONLY
        dst.Rad_Kappa[k]        = c.Rad_Kappa[k];
#endif
#ifdef RT_FLUXLIMITER
        dst.Rad_Flux_Limiter[k] = c.Rad_Flux_Limiter[k];
#endif
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        dst.ET[k]               = c.ET[k];
#endif
    }
#ifdef TRANSPORT_SUBSTEP_DYN_IR_KAPPA_ONLY
    dst.Rad_Kappa[RT_FREQ_BIN_INFRARED] = c.Rad_Kappa[RT_FREQ_BIN_INFRARED];
#endif
#ifdef RT_INFRARED
    dst.Radiation_Temperature = c.Radiation_Temperature;
#endif
}

static KOKKOS_INLINE_FUNCTION void pack_substep_cell_dyn_full(struct transport_substep_cell_compact &dst, const struct gas_cell_data &c)
{
    for(int k = 0; k < N_RT_FREQ_BINS; k++) {
        dst.Rad_E_gamma_Pred[k] = c.Rad_E_gamma_Pred[k];
        dst.Rad_Flux_Pred[k]    = c.Rad_Flux_Pred[k];
        dst.Rad_Kappa[k]        = c.Rad_Kappa[k];
#ifdef RT_FLUXLIMITER
        dst.Rad_Flux_Limiter[k] = c.Rad_Flux_Limiter[k];
#endif
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        dst.ET[k]               = c.ET[k];
#endif
    }
#ifdef RT_INFRARED
    dst.Radiation_Temperature = c.Radiation_Temperature;
#endif
}

static KOKKOS_INLINE_FUNCTION void pack_substep_cell_full(struct transport_substep_cell_compact &dst,
                                                          int idx,
                                                          struct particle_data *P_host,
                                                          const struct gas_cell_data *CellP_host)
{
    const struct particle_data &p = P_host[idx];
    if(p.Type != 0 || !(p.Mass > 0)) {
        memset(&dst, 0, sizeof(dst));
        return;
    }
    const struct gas_cell_data &c = CellP_host[idx];
    dst.Mass       = p.Mass;
    dst.Density    = c.Density;
    dst.V_code     = (c.Density > 0) ? ((double)p.Mass / (double)c.Density) : 0.0;
    dst.inv_V_code = (c.Density > 0) ? ((double)c.Density / (double)p.Mass) : 0.0;
    dst.dt_phys    = get_particle_timestep_in_physical(idx, P_host);
    dst.VelPred = c.VelPred;
#ifdef SHEARING_BOX
    dst.Pos     = p.Pos;
#endif
#ifdef SINK_WIND_SPAWN
    dst.ID              = p.ID;
    dst.ConditionNumber = c.ConditionNumber;
#ifdef MHD_CONSTRAINED_GRADIENT
    if(c.FlagForConstrainedGradients == 0) {dst.ConditionNumber *= -1;}
#endif
#endif
    pack_substep_cell_dyn_full(dst, c);
}

#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
static KOKKOS_INLINE_FUNCTION void pack_substep_cell_geom(struct transport_substep_cell_geom &dst,
                                                          int idx,
                                                          const struct particle_data *P_host,
                                                          const struct gas_cell_data *CellP_host)
{
    const struct particle_data &p = P_host[idx];
    if(p.Type != 0 || !(p.Mass > 0)) {
        memset(&dst, 0, sizeof(dst));
        dst.TimeBin = 0;
        return;
    }
    const struct gas_cell_data &c = CellP_host[idx];
    dst.Pos             = p.Pos;
    dst.KernelRadius    = p.KernelRadius;
    dst.NV_T            = c.NV_T;
    dst.ConditionNumber = c.ConditionNumber;
#ifdef GALSF_SUBGRID_WINDS
    dst.DelayTime       = c.DelayTime;
#endif
#ifdef HYDRO_MULTIFLUID
    dst.FluidType       = p.FluidType;
#endif
    dst.TimeBin         = p.TimeBin;
}

static inline bool hydro_substep_first_sparse_eligible(int n_rows_all, int n_gas_slots)
{
    return (n_rows_all > 0 && n_gas_slots > 0 && (long long)n_rows_all * 4LL < (long long)n_gas_slots);
}

static size_t hydro_substep_first_wakeup_dev_bytes(void)
{
    size_t b = 0;
    if(g_substep_first_any_wakeup) {b += sizeof(int);}
    if(g_substep_first_row_wakeup) {b += (size_t)g_substep_first_row_wakeup_cap * sizeof(unsigned char);}
    if(g_substep_first_wk_rows)    {b += (size_t)g_substep_first_wk_rows_cap * sizeof(int);}
    return b;
}

static bool hydro_substep_first_has_wakeup_dev_pool(void)
{
    return (g_substep_first_any_wakeup != nullptr
         || g_substep_first_row_wakeup != nullptr
         || g_substep_first_wk_rows != nullptr);
}

static void hydro_substep_first_geom_release(bool keep_row_wakeup = false, bool already_fenced = false,
                                             bool free_dev_geom = true, bool free_wakeup = false)
{
    const bool do_free_wk_meta = free_wakeup;
    const bool do_free_wk_rows = free_wakeup && !keep_row_wakeup;
    const bool free_any = (do_free_wk_meta && (g_substep_first_any_wakeup != nullptr
                                            || g_substep_first_wk_rows != nullptr))
                       || (do_free_wk_rows && g_substep_first_row_wakeup != nullptr)
                       || (free_dev_geom && g_substep_dev_geom_cells != nullptr);
    if(free_any && !already_fenced) {
        hydro_substep_release_fence_checked(g_substep_first_geom_release_lbl, "hydro_substep_first_geom_release");
        g_substep_first_geom_inflight = 0;
    }
    if(do_free_wk_meta) {
        if(g_substep_first_any_wakeup) {
            gizmo_gpu_free_device_unfenced(g_substep_first_any_wakeup);
            g_substep_first_any_wakeup = nullptr;
        }
        if(g_substep_first_wk_rows) {
            gizmo_gpu_free_device_unfenced(g_substep_first_wk_rows);
            g_substep_first_wk_rows = nullptr;
            g_substep_first_wk_rows_cap = 0;
        }
    }
    if(do_free_wk_rows && g_substep_first_row_wakeup) {
        gizmo_gpu_free_device_unfenced(g_substep_first_row_wakeup);
        g_substep_first_row_wakeup = nullptr;
        g_substep_first_row_wakeup_cap = 0;
    }
    if(free_dev_geom && g_substep_dev_geom_cells) {
        gizmo_gpu_free_device_unfenced(g_substep_dev_geom_cells);
        g_substep_dev_geom_cells = nullptr;
        g_substep_dev_geom_cap = 0;
    }
    if(do_free_wk_meta && do_free_wk_rows) {
        g_substep_first_wakeup_live = 0;
        g_substep_first_wakeup_inflight = 0;
    }
    g_substep_first_geom_active = 0;
    g_substep_first_sparse_only = 0;
    g_substep_first_any_inactive_local = 0;
}
#endif

static constexpr size_t GIZMO_SUBSTEP_PINNED_RETAIN_CAP_BYTES = 128ULL * 1024ULL * 1024ULL;
static constexpr size_t GIZMO_SUBSTEP_HOST_RETAIN_CAP_BYTES   = 256ULL * 1024ULL * 1024ULL;
static constexpr size_t GIZMO_SUBSTEP_DEV_POOL_CAP_BYTES      = 1024ULL * 1024ULL * 1024ULL;

static void hydro_substep_host_buffers_free(void)
{
    if(g_substep_host_full) {free(g_substep_host_full); g_substep_host_full = nullptr; g_substep_host_full_cap = 0;}
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    if(g_substep_host_geom) {free(g_substep_host_geom); g_substep_host_geom = nullptr; g_substep_host_geom_cap = 0;}
    if(g_substep_first_host_any_wakeup) {
        if(g_substep_first_host_any_wakeup_pinned) {gizmo_gpu_free_pinned_host(g_substep_first_host_any_wakeup);}
        else                                       {free(g_substep_first_host_any_wakeup);}
        g_substep_first_host_any_wakeup = nullptr; g_substep_first_host_any_wakeup_pinned = 0;
    }
    if(g_substep_first_host_row_wakeup) {
        if(g_substep_first_host_row_wakeup_pinned) {gizmo_gpu_free_pinned_host(g_substep_first_host_row_wakeup);}
        else                                       {free(g_substep_first_host_row_wakeup);}
        g_substep_first_host_row_wakeup = nullptr; g_substep_first_host_row_wakeup_pinned = 0; g_substep_first_host_row_wakeup_cap = 0;
    }
#endif
    if(g_substep_host_out)  {
        if(g_substep_host_out_pinned) {gizmo_gpu_free_pinned_host(g_substep_host_out);}
        else                          {free(g_substep_host_out);}
        g_substep_host_out = nullptr;
    }
    g_substep_host_out_pinned = 0;
    g_substep_host_out_cap = 0;
    if(g_substep_host_dyn)  {
        if(g_substep_host_dyn_pinned) {gizmo_gpu_free_pinned_host(g_substep_host_dyn);}
        else                          {free(g_substep_host_dyn);}
        g_substep_host_dyn = nullptr;
    }
    g_substep_host_dyn_pinned = 0;
    g_substep_host_dyn_cap = 0;
    std::vector<int>().swap(g_substep_ghost_idx_buf);
    std::vector<int>().swap(g_substep_touched_slots);
    std::vector<int>().swap(g_substep_touched_ghosts);
    std::vector<int>().swap(g_substep_touch_ht);
    g_substep_touch_ht_mask = 0u;
    g_substep_touch_ht_probe = 0u;
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    g_substep_direct_dirty_slots.release();
    g_substep_direct_dirty_class_mask = 0u;
    g_substep_direct_dirty_all_ghosts = false;
#endif
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    hydro_substep_invalidate_pending_touched_ghosts(/*force_sync_all=*/false);
#endif
    g_substep_touch_active = 0;
}

static size_t hydro_substep_dev_pool_total_bytes(void)
{
    return (size_t)g_substep_dev_cells_cap * sizeof(struct transport_substep_cell_compact)
         + (size_t)g_substep_dev_dyn_alloc_cap * sizeof(struct transport_substep_cell_dyn)
         + (size_t)g_substep_dev_out_alloc_cap * sizeof(struct transport_substep_out)
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
         + (size_t)g_substep_dev_geom_cap * sizeof(struct transport_substep_cell_geom)
         + hydro_substep_first_scratch_dev_bytes()
#endif
         ;
}

static void hydro_substep_cells_release(bool already_fenced = false, bool free_dev_pool = false)
{
    transport_substep_kick_drain_dual_streams("hydro_substep_cells_release");
    /* Retain g_substep_dev_{cells,geom_cells,dyn,out} up to GIZMO_SUBSTEP_DEV_POOL_CAP_BYTES
     * across non-decomp steps to avoid per-step raw hipMalloc/hipFree; always freed on
     * error/refused alloc, domain decomposition, and teardown. */
    const size_t dev_pool_b = hydro_substep_dev_pool_total_bytes();
    const bool drop_dev_pool = free_dev_pool || (dev_pool_b > GIZMO_SUBSTEP_DEV_POOL_CAP_BYTES);
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    const bool drop_wakeup_pool = drop_dev_pool || (hydro_substep_first_wakeup_dev_bytes() > GIZMO_SUBSTEP_WAKEUP_RETAIN_CAP_BYTES);
#endif
    const bool need_fence = !already_fenced && (
        g_substep_host_dyn_inflight || g_substep_dev_recv_inflight || g_substep_dev_out_inflight
        || (drop_dev_pool && (g_substep_dev_cells || g_substep_dev_dyn || g_substep_dev_out))
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
        || g_substep_first_wakeup_inflight || g_substep_first_geom_inflight
        || (drop_wakeup_pool && hydro_substep_first_has_wakeup_dev_pool())
        || (drop_dev_pool && (g_substep_dev_geom_cells || g_substep_first_hash_d || g_substep_first_summary_d))
#endif
    );
    if(need_fence) {
        hydro_substep_release_fence_checked(g_substep_cells_release_lbl, "hydro_substep_cells_release");
        already_fenced = true;
    }
    g_substep_host_dyn_inflight = 0;
    g_substep_dev_recv_inflight = 0;
    g_substep_dev_out_inflight = 0;
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    g_substep_first_kick_rows = 0;
    g_substep_first_kick_flags = 0;
    g_substep_first_wakeup_live = 0;
    g_substep_first_wakeup_inflight = 0;
    g_substep_first_geom_inflight = 0;
    hydro_substep_first_geom_release(false, already_fenced, drop_dev_pool, drop_wakeup_pool);
    if(drop_dev_pool) {hydro_substep_first_scratch_free_unfenced();}
#endif
    if(drop_dev_pool && g_substep_dev_out) {
        gizmo_gpu_free_device_unfenced(g_substep_dev_out);
        g_substep_dev_out = nullptr;
        g_substep_dev_out_alloc_cap = 0;
    }
    g_substep_dev_out_rows = 0;
    g_substep_defer_out_dl = 0;
    if(drop_dev_pool && g_substep_dev_dyn) {
        gizmo_gpu_free_device_unfenced(g_substep_dev_dyn);
        g_substep_dev_dyn = nullptr;
        g_substep_dev_dyn_alloc_cap = 0;
    }
    g_substep_dev_dyn_cap = 0;
    if(drop_dev_pool && g_substep_dev_cells) {
        gizmo_gpu_free_device_unfenced(g_substep_dev_cells);
        g_substep_dev_cells = nullptr;
        g_substep_dev_cells_cap = 0;
    }
    g_substep_dev_cells_slots = 0;
    g_substep_dev_cells_packed = 0;
    g_substep_dev_cells_active = 0;
#ifdef TRANSPORT_SUBSTEP_KICK_COMPACT_HBM
    hydro_substep_dev_cache_clear_pending_boundary_publish();
#endif
    g_substep_allow_later_full_pack = 0;
    g_substep_has_later_rows = 0;
    g_substep_dirty_prefix_max = 0;
    g_substep_prepacked_act_rows = 0;
    g_substep_ghost_sync_all = 0;
    g_substep_direct_ghost_recv_en = 0;
    g_substep_ghost_direct_synced = 0;
    g_substep_host_ghosts_stale = 0;
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    g_substep_direct_dirty_slots.release();
    g_substep_direct_dirty_class_mask = 0u;
    g_substep_direct_dirty_all_ghosts = false;
#endif
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    hydro_substep_invalidate_pending_touched_ghosts(/*force_sync_all=*/false);
#endif
    g_substep_touch_active = 0;
    std::vector<int>().swap(g_substep_ghost_idx_buf);
    const size_t dyn_b  = (size_t)g_substep_host_dyn_cap  * sizeof(struct transport_substep_cell_dyn);
    const size_t out_b  = (size_t)g_substep_host_out_cap  * sizeof(struct transport_substep_out);
    const size_t full_b = (size_t)g_substep_host_full_cap * sizeof(struct transport_substep_cell_compact);
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    const size_t geom_b = (size_t)g_substep_host_geom_cap * sizeof(struct transport_substep_cell_geom);
#else
    const size_t geom_b = 0;
#endif
    const size_t pinned_b = (g_substep_host_dyn_pinned ? dyn_b : 0) + (g_substep_host_out_pinned ? out_b : 0);
    if(pinned_b > GIZMO_SUBSTEP_PINNED_RETAIN_CAP_BYTES) {
        if(g_substep_host_dyn && g_substep_host_dyn_pinned) {
            gizmo_gpu_free_pinned_host(g_substep_host_dyn);
            g_substep_host_dyn = nullptr; g_substep_host_dyn_pinned = 0; g_substep_host_dyn_cap = 0;
        }
        if(g_substep_host_out && g_substep_host_out_pinned) {
            gizmo_gpu_free_pinned_host(g_substep_host_out);
            g_substep_host_out = nullptr; g_substep_host_out_pinned = 0; g_substep_host_out_cap = 0;
        }
    }
    const size_t cur_dyn_b = (size_t)g_substep_host_dyn_cap * sizeof(struct transport_substep_cell_dyn);
    const size_t cur_out_b = (size_t)g_substep_host_out_cap * sizeof(struct transport_substep_out);
    const size_t touch_b = (g_substep_touched_slots.capacity() + g_substep_touched_ghosts.capacity()
                          + g_substep_touch_ht.capacity()) * sizeof(int);
    if(full_b + geom_b + cur_dyn_b + cur_out_b + touch_b > GIZMO_SUBSTEP_HOST_RETAIN_CAP_BYTES) {
        if(g_substep_host_full) {
            free(g_substep_host_full); g_substep_host_full = nullptr; g_substep_host_full_cap = 0;
        }
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
        if(g_substep_host_geom) {
            free(g_substep_host_geom); g_substep_host_geom = nullptr; g_substep_host_geom_cap = 0;
        }
#endif
        std::vector<int>().swap(g_substep_touched_slots);
        std::vector<int>().swap(g_substep_touched_ghosts);
        std::vector<int>().swap(g_substep_touch_ht);
        g_substep_touch_ht_mask = 0u;
        g_substep_touch_ht_probe = 0u;
        if(cur_dyn_b + cur_out_b > GIZMO_SUBSTEP_HOST_RETAIN_CAP_BYTES) {
            hydro_substep_host_buffers_free();
        }
    }
    g_substep_touch_active = 0;
    g_substep_touch_ht.clear();
    g_substep_touch_ht_mask = 0u;
    g_substep_touch_ht_probe = 0u;
}

static bool hydro_substep_ensure_host_dyn(int need_cap)
{
    const int cap = (need_cap > g_substep_dev_dyn_cap) ? need_cap : g_substep_dev_dyn_cap;
    if(cap <= 0) {return false;}
    if(g_substep_host_dyn && g_substep_host_dyn_cap >= cap) {return true;}
    if(g_substep_host_dyn_inflight) {
        hydro_substep_release_fence_checked(g_substep_cells_release_lbl, "hydro_substep_ensure_host_dyn");
        g_substep_host_dyn_inflight = 0;
    }
    if(g_substep_host_dyn) {
        if(g_substep_host_dyn_pinned) {gizmo_gpu_free_pinned_host(g_substep_host_dyn);}
        else                          {free(g_substep_host_dyn);}
        g_substep_host_dyn = nullptr; g_substep_host_dyn_pinned = 0; g_substep_host_dyn_cap = 0;
    }
    const size_t dyn_bytes = (size_t)cap * sizeof(struct transport_substep_cell_dyn);
    g_substep_host_dyn = (struct transport_substep_cell_dyn *) gizmo_gpu_alloc_pinned_host(dyn_bytes, "tsub_host_dyn");
    if(g_substep_host_dyn) {g_substep_host_dyn_pinned = 1; g_substep_host_dyn_cap = cap; return true;}
    g_substep_host_dyn = (struct transport_substep_cell_dyn *) malloc(dyn_bytes);
    if(g_substep_host_dyn) {g_substep_host_dyn_cap = cap; return true;}
    return false;
}

static bool hydro_substep_ensure_host_out(int need_cap)
{
    const int cap = (need_cap > g_substep_dev_out_rows) ? need_cap : g_substep_dev_out_rows;
    if(cap <= 0) {return false;}
    if(g_substep_host_out && g_substep_host_out_cap >= cap) {return true;}
    if(g_substep_host_out) {
        if(g_substep_host_out_pinned) {gizmo_gpu_free_pinned_host(g_substep_host_out);}
        else                          {free(g_substep_host_out);}
        g_substep_host_out = nullptr; g_substep_host_out_pinned = 0; g_substep_host_out_cap = 0;
    }
    const size_t out_bytes = (size_t)cap * sizeof(struct transport_substep_out);
    g_substep_host_out = (struct transport_substep_out *) gizmo_gpu_alloc_pinned_host(out_bytes, "tsub_host_out");
    if(g_substep_host_out) {g_substep_host_out_pinned = 1; g_substep_host_out_cap = cap; return true;}
    g_substep_host_out = (struct transport_substep_out *) malloc(out_bytes);
    if(g_substep_host_out) {g_substep_host_out_cap = cap; return true;}
    return false;
}

static bool hydro_substep_ensure_dev_dyn(int need_cap)
{
    const int cap = (need_cap > g_substep_dev_dyn_cap) ? need_cap : g_substep_dev_dyn_cap;
    if(cap <= 0) {return false;}
    if(g_substep_dev_dyn && g_substep_dev_dyn_alloc_cap >= cap) {return true;}
    if(g_substep_dev_dyn) {
        hydro_substep_release_fence_checked(g_substep_cells_release_lbl, "hydro_substep_ensure_dev_dyn");
        g_substep_host_dyn_inflight = 0;
        gizmo_gpu_free_device_unfenced(g_substep_dev_dyn);
        g_substep_dev_dyn = nullptr;
        g_substep_dev_dyn_alloc_cap = 0;
    }
    const size_t dyn_bytes = (size_t)cap * sizeof(struct transport_substep_cell_dyn);
    if(!gizmo_device_has_room(dyn_bytes, 0.5)) {return false;}
    g_substep_dev_dyn = (struct transport_substep_cell_dyn *) gizmo_gpu_alloc_device(dyn_bytes, "tsub_dev_dyn");
    if(g_substep_dev_dyn) {g_substep_dev_dyn_alloc_cap = cap; return true;}
    return false;
}
#endif /* TRANSPORT_SUBSTEP_COMPACT_HBM */

int hydro_substep_dev_cache_can_prepack_kick(int n_act)
{
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    if(g_substep_dev_cells_active && g_substep_dev_cells_packed
       && g_substep_dirty_prefix_max == 0
       && n_act > 0 && n_act <= g_substep_dev_csr_rows && n_act <= g_substep_dev_dyn_cap
       && hydro_substep_ensure_host_dyn(n_act)) {
        return 1;
    }
#else
    (void)n_act;
#endif
    return 0;
}

void hydro_substep_dev_cache_prepack_row(int row, int cell_idx,
                                         const struct particle_data *p_cell,
                                         const struct gas_cell_data *c_cell)
{
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    if(p_cell != nullptr && c_cell != nullptr
       && cell_idx >= 0 && cell_idx < g_substep_dev_cells_slots
       && p_cell->Type == 0 && p_cell->Mass > 0) {
        g_substep_host_dyn[row].slot = cell_idx;
        pack_substep_cell_dyn(g_substep_host_dyn[row], *c_cell);
    } else {
        g_substep_host_dyn[row].slot = -1;
    }
#else
    (void)row; (void)cell_idx; (void)p_cell; (void)c_cell;
#endif
}

void hydro_substep_dev_cache_mark_cpu_kicked(int n_rows_kicked, int n_rows_prepacked)
{
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    if(g_substep_dev_cells_active && g_substep_dev_cells_packed) {
        if(n_rows_kicked > g_substep_dirty_prefix_max) {
            g_substep_dirty_prefix_max = n_rows_kicked;
        }
        if(n_rows_prepacked > 0 && n_rows_prepacked == n_rows_kicked && g_substep_dirty_prefix_max == n_rows_kicked) {
            g_substep_prepacked_act_rows = n_rows_prepacked;
        } else if(n_rows_kicked > 0) {
            g_substep_prepacked_act_rows = 0;
        }
    }
#else
    (void)n_rows_kicked; (void)n_rows_prepacked;
#endif
}

#ifdef TRANSPORT_SUBCYCLE
#if defined(KOKKOS_ENABLE_CUDA)
/* Grow-only device-HBM read mirror of P[] and CellP[] for non-cached transport substeps
 * on coherent unified-memory GPUs (e.g., COSMIC_RAY_FLUID or TRANSPORT_SUBCYCLE_COOLING
 * where HYDRO_PAIR_SUBSTEP_CACHED_GEOM is off). Mirrors P once per macro-step and active
 * gas + ghost CellP slices once per substep, skipping the non-gas particle hole [N_gas, num_local)
 * whenever the CSR is verified hole-free. */
static struct particle_data *g_tsub_hbm_p = nullptr;
static struct gas_cell_data *g_tsub_hbm_c = nullptr;
static size_t g_tsub_hbm_cap_p = 0;
static size_t g_tsub_hbm_cap_c = 0;
static size_t g_tsub_hbm_mirror_slots = 0;
static int g_tsub_hbm_n_p_total = 0;
static int g_tsub_hbm_n_local_gas = 0;
static int g_tsub_hbm_num_local = 0;
static int g_tsub_hbm_n_gas = 0;
static int g_tsub_hbm_n_ghost = 0;
static const struct particle_data *g_tsub_hbm_src_p = nullptr;
static const struct gas_cell_data *g_tsub_hbm_src_c = nullptr;
static int g_tsub_hbm_c_valid = 0;
static int g_tsub_hbm_hole_checked = 0;
static int g_tsub_hbm_hole_ok = 0;
static int g_tsub_hbm_hole_use_dev_csr = 0;
static int g_tsub_hbm_hole_act_n = 0;
static int64_t g_tsub_hbm_hole_pair_n = 0;
static int g_tsub_hbm_hole_n_gas = 0;
static int g_tsub_hbm_hole_num_local = 0;
static const int *g_tsub_hbm_hole_active = nullptr;
static const int *g_tsub_hbm_hole_neighbors = nullptr;
static int g_tsub_hbm_in_use = 0;
static std::vector<int> g_tsub_hbm_dirty_local;
static std::vector<unsigned char> g_tsub_hbm_dirty_flags;
static int *g_tsub_hbm_dirty_dev = nullptr;
static size_t g_tsub_hbm_dirty_dev_cap = 0;

struct alignas(16) TsubHbmChunk16 { uint64_t a, b; };

static void tsub_hbm_stream_copy(void *dst, const void *src, size_t bytes)
{
    if(bytes == 0 || !dst || !src) {return;}
    const uintptr_t ad = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t as = reinterpret_cast<uintptr_t>(src);
    if(((ad | as) & 15u) == 0 && (bytes & 15u) == 0) {
        TsubHbmChunk16 *d16 = reinterpret_cast<TsubHbmChunk16 *>(dst);
        const TsubHbmChunk16 *s16 = reinterpret_cast<const TsubHbmChunk16 *>(src);
        const size_t n16 = bytes >> 4;
        Kokkos::parallel_for("tsub_hbm_copy16", Kokkos::RangePolicy<size_t>(0, n16),
            KOKKOS_LAMBDA(const size_t i) { d16[i] = s16[i]; });
    } else if(((ad | as) & 7u) == 0 && (bytes & 7u) == 0) {
        uint64_t *d8 = reinterpret_cast<uint64_t *>(dst);
        const uint64_t *s8 = reinterpret_cast<const uint64_t *>(src);
        const size_t n8 = bytes >> 3;
        Kokkos::parallel_for("tsub_hbm_copy8", Kokkos::RangePolicy<size_t>(0, n8),
            KOKKOS_LAMBDA(const size_t i) { d8[i] = s8[i]; });
    } else {
        unsigned char *d1 = reinterpret_cast<unsigned char *>(dst);
        const unsigned char *s1 = reinterpret_cast<const unsigned char *>(src);
        Kokkos::parallel_for("tsub_hbm_copy1", Kokkos::RangePolicy<size_t>(0, bytes),
            KOKKOS_LAMBDA(const size_t i) { d1[i] = s1[i]; });
    }
}

extern "C" void tsub_hbm_mirror_invalidate(void)
{
    g_tsub_hbm_c_valid = 0;
    g_tsub_hbm_hole_checked = 0;
    g_tsub_hbm_hole_ok = 0;
    for(const int i : g_tsub_hbm_dirty_local) {
        if(i >= 0 && (size_t)i < g_tsub_hbm_dirty_flags.size()) {g_tsub_hbm_dirty_flags[(size_t)i] = 0;}
    }
    g_tsub_hbm_dirty_local.clear();
}

extern "C" void tsub_hbm_mirror_mark_dirty(int index)
{
    if(!g_tsub_hbm_c_valid || index < 0 || index >= g_tsub_hbm_n_gas) {return;}
    try {
        if(g_tsub_hbm_dirty_flags.empty()) {g_tsub_hbm_dirty_flags.resize((size_t)g_tsub_hbm_n_local_gas, 0);}
        if(!g_tsub_hbm_dirty_flags[(size_t)index]) {
            g_tsub_hbm_dirty_flags[(size_t)index] = 1;
            g_tsub_hbm_dirty_local.push_back(index);
        }
    } catch(const std::bad_alloc &) {
        /* A failed dirty-list growth must never leave a stale read mirror in use. */
        tsub_hbm_mirror_invalidate();
    }
}

extern "C" void tsub_hbm_mirror_mark_dirty_list(const int *indices, int count)
{
    if(!g_tsub_hbm_c_valid || !indices || count <= 0) {return;}
    for(int n = 0; n < count; n++) {tsub_hbm_mirror_mark_dirty(indices[n]);}
}

extern "C" int tsub_hbm_mirror_is_valid(void)
{
    return g_tsub_hbm_c_valid ? 1 : 0;
}

static void tsub_hbm_free_unfenced(void)
{
    if(g_tsub_hbm_p) { gizmo_gpu_free_device_unfenced(g_tsub_hbm_p); g_tsub_hbm_p = nullptr; }
    if(g_tsub_hbm_c) { gizmo_gpu_free_device_unfenced(g_tsub_hbm_c); g_tsub_hbm_c = nullptr; }
    g_tsub_hbm_cap_p = 0;
    g_tsub_hbm_cap_c = 0;
    g_tsub_hbm_mirror_slots = 0;
    g_tsub_hbm_n_p_total = 0;
    g_tsub_hbm_n_local_gas = 0;
    g_tsub_hbm_num_local = 0;
    g_tsub_hbm_n_gas = 0;
    g_tsub_hbm_n_ghost = 0;
    g_tsub_hbm_src_p = nullptr;
    g_tsub_hbm_src_c = nullptr;
    if(g_tsub_hbm_dirty_dev) {gizmo_gpu_free_device_unfenced(g_tsub_hbm_dirty_dev); g_tsub_hbm_dirty_dev = nullptr;}
    g_tsub_hbm_dirty_dev_cap = 0;
    tsub_hbm_mirror_invalidate();
    g_tsub_hbm_dirty_flags.clear();
}

struct TsubHbmInUseGuard {
    int *flag;
    ~TsubHbmInUseGuard() { if(flag) {*flag = 0;} }
};

/* Refresh grow-only HBM read mirror of P[] and CellP[] for large-N transport substeps
 * (both cached-geometry and full/gradient sub-step kernels) on coherent unified-memory GPUs.
 * Callers MUST read through (*kp_out, *kc_out) and write through the original (P_gpu, CellP_gpu). */
static bool tsub_hbm_prepare_read_mirror(
    bool host_zero_copy, int num_total, int num_active, int64_t csr_total_pairs,
    int n_substeps, bool use_dev_csr, int full_act_n, int64_t full_pair_n,
    const int *active, const int *neighbors,
    struct particle_data *P_gpu, struct gas_cell_data *CellP_gpu,
    struct particle_data **kp_out, struct gas_cell_data **kc_out)
{
    if(host_zero_copy || num_total <= 0 || !gizmo_particle_storage_is_host_resident()) {return false;}
    constexpr int       TSUB_HBM_MIN_ACTIVE         = 4096;
    constexpr long long TSUB_HBM_MAX_COPY_RATIO     = 4;
    constexpr int64_t   TSUB_HBM_MIN_PAIRS_PER_COPY = 12;
    const int num_local   = ghost_get_num_local();
    const int n_ghost     = ghost_get_num_ghosts();
    const int n_local_gas = (N_gas > 0 && N_gas <= num_local) ? N_gas : num_local;
    const long long n_gas_copy = (long long)n_local_gas + (long long)n_ghost;
    if(!(num_active >= TSUB_HBM_MIN_ACTIVE &&
         (n_ghost == 0 || (num_local >= 0 && num_local + n_ghost <= num_total)) &&
         n_gas_copy > 0 &&
         n_substeps > 1 &&
         n_gas_copy <= (long long)num_active * TSUB_HBM_MAX_COPY_RATIO * (long long)n_substeps &&
         (int64_t)n_substeps * csr_total_pairs >= (int64_t)n_gas_copy * TSUB_HBM_MIN_PAIRS_PER_COPY)) {
        return false;
    }
    if(num_local < n_local_gas || num_local + n_ghost > num_total) {return false;}
    const size_t mirror_slots = (size_t)IMAX(n_local_gas, num_local + n_ghost);
    const bool identity_changed = !g_tsub_hbm_c_valid ||
        g_tsub_hbm_src_p != P_gpu || g_tsub_hbm_src_c != CellP_gpu ||
        g_tsub_hbm_n_p_total != num_total || g_tsub_hbm_n_gas != n_local_gas ||
        g_tsub_hbm_num_local != num_local || g_tsub_hbm_n_ghost != n_ghost ||
        g_tsub_hbm_mirror_slots != mirror_slots;
    if(identity_changed) {tsub_hbm_mirror_invalidate();}
    /* Hold in-use across every allocation below (caller owns TsubHbmInUseGuard) so an
     * allocation-retry pool trim can never evict the mirror while it is being refreshed. */
    g_tsub_hbm_in_use = 1;
    const size_t bytes_p = mirror_slots * sizeof(struct particle_data);
    const size_t bytes_c = mirror_slots * sizeof(struct gas_cell_data);
    const size_t need_bytes = bytes_p + bytes_c;
    if(g_tsub_hbm_p == nullptr || g_tsub_hbm_c == nullptr ||
       g_tsub_hbm_cap_p < bytes_p || g_tsub_hbm_cap_c < bytes_c) {
        Kokkos::fence("tsub_hbm_realloc");
        tsub_hbm_free_unfenced();
        if(gizmo_device_has_room(need_bytes, 0.75)) {
            g_tsub_hbm_p = (struct particle_data *) gizmo_gpu_alloc_device(bytes_p, "tsub_p_hbm");
            g_tsub_hbm_c = g_tsub_hbm_p
                ? (struct gas_cell_data *) gizmo_gpu_alloc_device(bytes_c, "tsub_cellp_hbm")
                : nullptr;
            if(g_tsub_hbm_p && g_tsub_hbm_c) {
                g_tsub_hbm_cap_p = bytes_p;
                g_tsub_hbm_cap_c = bytes_c;
            } else {
                tsub_hbm_free_unfenced();
            }
        }
    }
    if(!g_tsub_hbm_p || !g_tsub_hbm_c) {return false;}
    const bool hole_key_changed = !g_tsub_hbm_hole_checked ||
        g_tsub_hbm_hole_use_dev_csr != (use_dev_csr ? 1 : 0) ||
        g_tsub_hbm_hole_act_n != full_act_n ||
        g_tsub_hbm_hole_pair_n != full_pair_n ||
        g_tsub_hbm_hole_n_gas != n_local_gas ||
        g_tsub_hbm_hole_num_local != num_local ||
        g_tsub_hbm_hole_active != active ||
        g_tsub_hbm_hole_neighbors != neighbors;
    if(hole_key_changed) {
        int act_hit = 0;
        int ngb_hit = 0;
        const int lo = n_local_gas;
        const int hi = num_local;
        Kokkos::parallel_reduce("tsub_hbm_check_act", Kokkos::RangePolicy<>(0, full_act_n),
            KOKKOS_LAMBDA(const int a, int &bad) {
                const int idx = active[a];
                if(idx < 0 || idx >= num_total || (idx >= lo && idx < hi)) {bad = 1;}
            }, Kokkos::Max<int>(act_hit));
        if(act_hit <= 0 && full_pair_n > 0) {
            Kokkos::parallel_reduce("tsub_hbm_check_ngb", Kokkos::RangePolicy<int64_t>(0, full_pair_n),
                KOKKOS_LAMBDA(const int64_t n, int &bad) {
                    const int idx = neighbors[n];
                    if(idx < 0 || idx >= num_total || (idx >= lo && idx < hi)) {bad = 1;}
                }, Kokkos::Max<int>(ngb_hit));
        }
        g_tsub_hbm_hole_checked = 1;
        g_tsub_hbm_hole_ok = (act_hit <= 0 && ngb_hit <= 0) ? 1 : 0;
        g_tsub_hbm_hole_use_dev_csr = use_dev_csr ? 1 : 0;
        g_tsub_hbm_hole_act_n = full_act_n;
        g_tsub_hbm_hole_pair_n = full_pair_n;
        g_tsub_hbm_hole_n_gas = n_local_gas;
        g_tsub_hbm_hole_num_local = num_local;
        g_tsub_hbm_hole_active = active;
        g_tsub_hbm_hole_neighbors = neighbors;
    }
    if(!g_tsub_hbm_hole_ok) {return false;}
    if(identity_changed) {
        if(n_local_gas > 0) {
            tsub_hbm_stream_copy(g_tsub_hbm_p, P_gpu, (size_t)n_local_gas * sizeof(struct particle_data));
            tsub_hbm_stream_copy(g_tsub_hbm_c, CellP_gpu, (size_t)n_local_gas * sizeof(struct gas_cell_data));
        }
    } else if(!g_tsub_hbm_dirty_local.empty()) {
        const size_t dirty_n = g_tsub_hbm_dirty_local.size();
        if(dirty_n * 2 >= (size_t)n_local_gas) {
            /* Once half the local gas is dirty, a full contiguous transfer is
             * cheaper than an index gather and is fully coalesced by the
             * byte/chunk copy below.  P is refreshed too: the transport
             * kernel only scatters wakeup in the common path, but retaining a
             * complete read mirror is required if another enabled transport
             * option writes a particle field. */
            tsub_hbm_stream_copy(g_tsub_hbm_p, P_gpu,
                                 (size_t)n_local_gas * sizeof(struct particle_data));
            tsub_hbm_stream_copy(g_tsub_hbm_c, CellP_gpu,
                                 (size_t)n_local_gas * sizeof(struct gas_cell_data));
        } else {
        if(dirty_n > g_tsub_hbm_dirty_dev_cap) {
            int *old_dirty = g_tsub_hbm_dirty_dev;
            g_tsub_hbm_dirty_dev = nullptr;
            g_tsub_hbm_dirty_dev_cap = 0;
            if(old_dirty) {gizmo_gpu_free_device(old_dirty);}
            int *new_dirty = (int *)gizmo_gpu_alloc_device(dirty_n * sizeof(int), "tsub_hbm_dirty");
            if(!new_dirty) {tsub_hbm_mirror_invalidate(); return false;}
            g_tsub_hbm_dirty_dev = new_dirty;
            g_tsub_hbm_dirty_dev_cap = dirty_n;
        }
        try {
            using DInt = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            using HInt = Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            Kokkos::deep_copy(DInt(g_tsub_hbm_dirty_dev, dirty_n), HInt(g_tsub_hbm_dirty_local.data(), dirty_n));
            const int *dirty = g_tsub_hbm_dirty_dev;
            struct particle_data *mirror_p = g_tsub_hbm_p;
            struct gas_cell_data *mirror_c = g_tsub_hbm_c;
            const size_t p_chunks = (sizeof(struct particle_data) + 15) / 16;
            const size_t c_chunks = (sizeof(struct gas_cell_data) + 15) / 16;
            const size_t total_chunks = dirty_n * (p_chunks + c_chunks);
            Kokkos::parallel_for("tsub_hbm_gather_dirty", Kokkos::RangePolicy<size_t>(0, total_chunks),
                KOKKOS_LAMBDA(const size_t tid) {
                    const size_t q = tid / (p_chunks + c_chunks);
                    const size_t local = tid - q * (p_chunks + c_chunks);
                    const int i = dirty[q];
                    const bool copy_p = local < p_chunks;
                    const size_t chunk = copy_p ? local : local - p_chunks;
                    const size_t bytes = copy_p ? sizeof(struct particle_data) : sizeof(struct gas_cell_data);
                    const unsigned char *src = copy_p
                        ? reinterpret_cast<const unsigned char *>(P_gpu + i)
                        : reinterpret_cast<const unsigned char *>(CellP_gpu + i);
                    unsigned char *dst = copy_p
                        ? reinterpret_cast<unsigned char *>(mirror_p + i)
                        : reinterpret_cast<unsigned char *>(mirror_c + i);
                    const size_t begin = chunk * 16;
                    const size_t end = (begin + 16 < bytes) ? begin + 16 : bytes;
                    for(size_t b = begin; b < end; b++) {dst[b] = src[b];}
                });
        } catch(const std::exception &) {tsub_hbm_mirror_invalidate(); return false;}
        }
    }
    if(n_ghost > 0) {
        tsub_hbm_stream_copy(g_tsub_hbm_p + num_local, P_gpu + num_local,
                             (size_t)n_ghost * sizeof(struct particle_data));
        tsub_hbm_stream_copy(g_tsub_hbm_c + num_local, CellP_gpu + num_local,
                             (size_t)n_ghost * sizeof(struct gas_cell_data));
    }
    g_tsub_hbm_mirror_slots = mirror_slots;
    g_tsub_hbm_n_p_total   = num_total;
    g_tsub_hbm_n_local_gas = n_local_gas;
    g_tsub_hbm_num_local   = num_local;
    g_tsub_hbm_n_gas       = n_local_gas;
    g_tsub_hbm_n_ghost     = n_ghost;
    g_tsub_hbm_src_p       = P_gpu;
    g_tsub_hbm_src_c       = CellP_gpu;
    g_tsub_hbm_c_valid     = 1;
    if(g_tsub_hbm_dirty_flags.size() != (size_t)n_local_gas) {
        try {g_tsub_hbm_dirty_flags.assign((size_t)n_local_gas, 0);}
        catch(const std::bad_alloc &) {tsub_hbm_mirror_invalidate(); return false;}
    }
    for(const int i : g_tsub_hbm_dirty_local) {g_tsub_hbm_dirty_flags[(size_t)i] = 0;}
    g_tsub_hbm_dirty_local.clear();
    g_tsub_hbm_in_use      = 1;
    *kp_out = g_tsub_hbm_p;
    *kc_out = g_tsub_hbm_c;
    return true;
}
#else
extern "C" void tsub_hbm_mirror_invalidate(void) {}
extern "C" void tsub_hbm_mirror_mark_dirty(int) {}
extern "C" void tsub_hbm_mirror_mark_dirty_list(const int *, int) {}
extern "C" int  tsub_hbm_mirror_is_valid(void) {return 0;}
#endif
#endif

static bool g_transport_substep_async_pending = false;

void transport_substep_async_note_pending(void)
{
    g_transport_substep_async_pending = true;
}

void transport_substep_async_note_fenced(void)
{
    g_transport_substep_async_pending = false;
}

void transport_substep_async_drain(const char *who)
{
    transport_substep_kick_drain_dual_streams(who);
    if(!g_transport_substep_async_pending) {return;}
    const char *label = (who && who[0]) ? who : "transport_substep_async_drain";
    hydro_substep_release_fence_checked("tsub_async_drain", label, /*default_stream_only=*/true);
    ghost_plan_device_recv_fenced();
    if(gizmo_gpu_check_last_error(label, 0, 0) != 0) {
        gizmo_request_controlled_stop(90009001,
            "transport_substep_async_drain: deferred substep kernel GPU error",
            __FILE__, __LINE__, __FUNCTION__);
    }
    g_transport_substep_async_pending = false;
}

bool hydro_substep_dev_cache_release(void)
{
    transport_substep_kick_drain_dual_streams("hydro_substep_dev_cache_release");
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    const bool was_long_meta_pending = g_substep_long_meta_pending_sync;
    g_substep_long_meta_pending_sync = false;
    g_substep_long_ids_valid = false;
    g_substep_long_host_synced = false;
    g_substep_dev_long_n_bounds = 0;
    g_substep_long_ids.clear();
#endif
    bool did_fence = false;
    const bool free_csr_pool = hydro_substep_dev_csr_has_storage() && !g_substep_dev_pool_acquiring
                            && !g_substep_uploaded_neighbors && hydro_substep_dev_csr_pool_bytes() > GIZMO_SUBSTEP_CSR_RETAIN_CAP_BYTES;
    const bool was_async_pending = g_transport_substep_async_pending;
    /* Fence only when live/in-flight device work or buffers being freed exist; idle retained
     * pool storage (CSR / g_substep_dev_cells / g_substep_dev_geom_cells with active==0) must
     * not trigger a global Kokkos fence on subsequent host-only tiny steps. */
    const bool any_dev = (g_substep_dev_csr_active != 0 || free_csr_pool || was_async_pending)
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
        || (g_substep_dev_cells_active != 0 || g_substep_host_dyn_inflight != 0 || g_substep_dev_recv_inflight != 0 || g_substep_dev_out_inflight != 0 || was_long_meta_pending)
#endif
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
        || (g_substep_first_wakeup_inflight != 0 || g_substep_first_geom_inflight != 0)
#endif
        ;
    if(any_dev) {
        hydro_substep_release_fence_checked(g_substep_dev_cache_release_lbl, "hydro_substep_dev_cache_release");
        ghost_plan_device_recv_fenced();
        if(was_async_pending && gizmo_gpu_check_last_error("hydro_substep_dev_cache_release", 0, 0) != 0) {
            gizmo_request_controlled_stop(90009001,
                "hydro_substep_dev_cache_release: deferred substep kernel GPU error",
                __FILE__, __LINE__, __FUNCTION__);
        }
        g_transport_substep_async_pending = false;
        did_fence = true;
    }
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    hydro_substep_cells_release(did_fence);
#endif
#if defined(TRANSPORT_SUBCYCLE) && defined(KOKKOS_ENABLE_CUDA)
    tsub_hbm_mirror_invalidate();
#endif
    if(free_csr_pool) {
        hydro_substep_dev_csr_free_unfenced();
    } else {
        g_substep_dev_csr_rows = 0;
        g_substep_dev_csr_pairs = 0;
        g_substep_dev_csr_active = 0;
        g_substep_borrowed_neighbors = nullptr;
        g_substep_borrowed_active = nullptr;
        g_substep_borrowed_offsets = nullptr;
#if defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(TRANSPORT_SUBCYCLE)
        g_tsub_grad_row_split.invalidate();
#endif
    }
    return did_fence;
}

void hydro_substep_dev_pool_trim(void)
{
    (void) hydro_substep_dev_pool_trim_if_idle();
}

static int g_tsub_prune_in_use = 0;
static bool tsub_prune_scratch_has_storage(void);
static void tsub_prune_scratch_free_unfenced(void);

#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
static int hydro_substep_drop_idle_pool_checked(const char *tag)
{
    transport_substep_kick_drain_dual_streams(tag ? tag : "hydro_substep_drop_idle_pool");
    std::string fence_label, recover_label;
    try {
        fence_label.assign(tag ? tag : "hydro_substep_drop_idle_pool");
        recover_label.assign("hydro_substep_drop_idle_pool_recover");
    } catch(...) {
        return 0; /* host OOM preparing optional trim label: decline trim cleanly */
    }
    try {
        Kokkos::fence(fence_label);
    } catch(const std::exception &e) {
        try {
            Kokkos::fence(recover_label);
        } catch(const std::exception &re) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "%s: optional trim recovery fence failed: %s",
                     tag ? tag : "hydro_substep_drop_idle_pool", re.what());
            gizmo_fatal_hard_exit_reviewed(90009004, fmsg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009004, "hydro_substep_drop_idle_pool_checked: optional trim recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        char fmsg[256];
        snprintf(fmsg, sizeof(fmsg), "%s: optional idle-pool trim fence failed: %s",
                 tag ? tag : "hydro_substep_drop_idle_pool", e.what());
        gizmo_request_controlled_stop(90009004, fmsg, __FILE__, __LINE__, __FUNCTION__);
        return 0; /* recovery fence established device health: leave idle pool intact, stop collectively */
    } catch(...) {
        try {
            Kokkos::fence(recover_label);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009004, "hydro_substep_drop_idle_pool_checked: optional trim recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009004, "hydro_substep_drop_idle_pool_checked: optional idle-pool trim fence failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 0;
    }
    try {
        hydro_substep_cells_release(/*already_fenced=*/true, /*free_dev_pool=*/true);
        if(g_substep_dev_csr_active == 0) {
            hydro_substep_dev_csr_free_unfenced();
        }
        if(g_tsub_subseq_in_use == 0) {tsub_subseq_scratch_free_unfenced();}
        if(g_hydro_eval_wk_in_use == 0) {hydro_eval_wk_free_unfenced();}
        if(g_tsub_prune_in_use == 0) {tsub_prune_scratch_free_unfenced();}
    } catch(const std::exception &e) {
        char fmsg[256];
        snprintf(fmsg, sizeof(fmsg), "%s: pool release failed: %s", tag ? tag : "hydro_substep_drop_idle_pool", e.what());
        gizmo_fatal_hard_exit_reviewed(90009004, fmsg, __FILE__, __LINE__, __FUNCTION__);
    } catch(...) {
        gizmo_fatal_hard_exit_reviewed(90009004, "hydro_substep_drop_idle_pool_checked: pool release failed",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    return 1;
}
#endif

extern "C" int hydro_substep_dev_pool_trim_if_idle(void)
{
    if(g_substep_dev_pool_acquiring != 0) {return 0;}
    const bool have_idle_csr = g_substep_dev_csr_active == 0 && hydro_substep_dev_csr_has_storage();
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    if(g_substep_dev_cells_active != 0) {
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
        /* Once the first-pass kernel has finished (g_substep_first_geom_active == 0),
         * g_substep_dev_geom_cells is idle even while g_substep_dev_cells stays live
         * for wakeup/substeps 1..N; reclaim it independently under HBM pressure. */
        if(g_substep_dev_geom_cells != nullptr && g_substep_first_geom_active == 0) {
            std::string fence_label, recover_label;
            try {
                fence_label.assign("hydro_substep_trim_idle_geom");
                recover_label.assign("hydro_substep_trim_idle_geom_recover");
            } catch(...) {
                return 0; /* host OOM preparing optional trim label: decline trim cleanly */
            }
            try {
                Kokkos::fence(fence_label);
            } catch(const std::exception &e) {
                try {
                    Kokkos::fence(recover_label);
                } catch(const std::exception &re) {
                    char fmsg[256];
                    snprintf(fmsg, sizeof(fmsg), "hydro_substep_trim_idle_geom: recovery fence failed: %s", re.what());
                    gizmo_fatal_hard_exit_reviewed(90009004, fmsg, __FILE__, __LINE__, __FUNCTION__);
                } catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009004, "hydro_substep_trim_idle_geom: recovery fence failed",
                                                   __FILE__, __LINE__, __FUNCTION__);
                }
                char fmsg[256];
                snprintf(fmsg, sizeof(fmsg), "hydro_substep_trim_idle_geom: optional trim fence failed: %s", e.what());
                gizmo_request_controlled_stop(90009004, fmsg, __FILE__, __LINE__, __FUNCTION__);
                return 0; /* recovery fence established device health: leave idle geom intact, stop collectively */
            } catch(...) {
                try {
                    Kokkos::fence(recover_label);
                } catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009004, "hydro_substep_trim_idle_geom: recovery fence failed",
                                                   __FILE__, __LINE__, __FUNCTION__);
                }
                gizmo_request_controlled_stop(90009004, "hydro_substep_trim_idle_geom: optional trim fence failed",
                                              __FILE__, __LINE__, __FUNCTION__);
                return 0;
            }
            gizmo_gpu_free_device_unfenced(g_substep_dev_geom_cells);
            g_substep_dev_geom_cells = nullptr;
            g_substep_dev_geom_cap = 0;
            g_substep_first_geom_inflight = 0;
            if(!g_substep_first_scratch_in_use) {
                hydro_substep_first_scratch_free_unfenced();
            }
            return 1;
        }
        if(!g_substep_first_scratch_in_use && (g_substep_first_hash_d != nullptr || g_substep_first_summary_d != nullptr || g_substep_first_meta_pin != nullptr)) {
            hydro_substep_first_scratch_free_unfenced();
            return 1;
        }
#endif
        return 0;
    }
    bool have_pool = have_idle_csr || (g_substep_dev_cells != nullptr)
                  || (g_substep_dev_dyn != nullptr) || (g_substep_dev_out != nullptr)
                  || (!g_tsub_subseq_in_use && (g_tsub_subseq_buf_dev != nullptr || g_tsub_subseq_flag_dev != nullptr || g_tsub_subseq_flag_pin != nullptr))
                  || (!g_hydro_eval_wk_in_use && (g_hydro_eval_wk_dev != nullptr || g_hydro_eval_wk_pin != nullptr))
                  || (!g_tsub_prune_in_use && tsub_prune_scratch_has_storage());
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    have_pool = have_pool || (g_substep_dev_geom_cells != nullptr)
                          || (!g_substep_first_scratch_in_use && (g_substep_first_hash_d != nullptr || g_substep_first_summary_d != nullptr || g_substep_first_meta_pin != nullptr))
                          || (!g_substep_first_wakeup_live && hydro_substep_first_has_wakeup_dev_pool());
#endif
#if defined(TRANSPORT_SUBCYCLE) && defined(KOKKOS_ENABLE_CUDA)
    const bool have_idle_tsub_hbm = (g_tsub_hbm_in_use == 0 && (g_tsub_hbm_p != nullptr || g_tsub_hbm_c != nullptr));
#else
    const bool have_idle_tsub_hbm = false;
#endif
    if(!have_pool && !have_idle_tsub_hbm) {return 0;}
    int rc_drop = 0;
    if(have_pool) {
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
        if(g_substep_first_wakeup_live == 0)
#endif
        {
            rc_drop = hydro_substep_drop_idle_pool_checked("hydro_substep_dev_pool_trim_if_idle");
        }
    }
#if defined(TRANSPORT_SUBCYCLE) && defined(KOKKOS_ENABLE_CUDA)
    if(have_idle_tsub_hbm) {
        if(!rc_drop) {
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
            if(g_substep_first_wakeup_live != 0) {return 0;}
#endif
            if(!hydro_substep_drop_idle_pool_checked("hydro_substep_trim_idle_hbm")) {return 0;}
        }
        tsub_hbm_free_unfenced();
        rc_drop = 1;
    }
#endif
    return rc_drop;
#else
#if defined(TRANSPORT_SUBCYCLE) && defined(KOKKOS_ENABLE_CUDA)
    const bool have_idle_tsub_hbm = (g_tsub_hbm_in_use == 0 && (g_tsub_hbm_p != nullptr || g_tsub_hbm_c != nullptr));
#else
    const bool have_idle_tsub_hbm = false;
#endif
    const bool have_idle_subseq = (!g_tsub_subseq_in_use && (g_tsub_subseq_buf_dev != nullptr || g_tsub_subseq_flag_dev != nullptr || g_tsub_subseq_flag_pin != nullptr));
    const bool have_idle_wk = (!g_hydro_eval_wk_in_use && (g_hydro_eval_wk_dev != nullptr || g_hydro_eval_wk_pin != nullptr));
    const bool have_idle_prune = (!g_tsub_prune_in_use && tsub_prune_scratch_has_storage());
    if(!have_idle_csr && !have_idle_tsub_hbm && !have_idle_subseq && !have_idle_wk && !have_idle_prune) {return 0;}
    std::string fence_label, recover_label;
    try {
        fence_label.assign("hydro_substep_trim_idle_csr");
        recover_label.assign("hydro_substep_trim_idle_csr_recover");
    } catch(...) {
        return 0;
    }
    try {
        Kokkos::fence(fence_label);
    } catch(const std::exception &e) {
        try {
            Kokkos::fence(recover_label);
        } catch(const std::exception &re) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "hydro_substep_trim_idle_csr: recovery fence failed: %s", re.what());
            gizmo_fatal_hard_exit_reviewed(90009004, fmsg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009004, "hydro_substep_trim_idle_csr: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        char fmsg[256];
        snprintf(fmsg, sizeof(fmsg), "hydro_substep_trim_idle_csr: optional trim fence failed: %s", e.what());
        gizmo_request_controlled_stop(90009004, fmsg, __FILE__, __LINE__, __FUNCTION__);
        return 0;
    } catch(...) {
        try {
            Kokkos::fence(recover_label);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009004, "hydro_substep_trim_idle_csr: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009004, "hydro_substep_trim_idle_csr: optional trim fence failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 0;
    }
    if(have_idle_csr) {hydro_substep_dev_csr_free_unfenced();}
    if(have_idle_subseq) {tsub_subseq_scratch_free_unfenced();}
    if(have_idle_wk) {hydro_eval_wk_free_unfenced();}
    if(have_idle_prune) {tsub_prune_scratch_free_unfenced();}
#if defined(TRANSPORT_SUBCYCLE) && defined(KOKKOS_ENABLE_CUDA)
    if(have_idle_tsub_hbm) {tsub_hbm_free_unfenced();}
#endif
    return 1;
#endif
}

void hydro_substep_host_cache_release(void)
{
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    transport_level_gpu_end(nullptr, 0);
    gizmo_gpu_free_pinned_host(g_substep_level_host_result);
    g_substep_level_host_result = nullptr;
    g_substep_level_host_capacity = 0;
    for(int *buf : g_substep_level_retired_host_results) {gizmo_gpu_free_pinned_host(buf);}
    g_substep_level_retired_host_results.clear();
#endif
    hydro_substep_dev_cache_release();
    if(hydro_substep_dev_csr_has_storage()
       || g_tsub_subseq_buf_dev || g_tsub_subseq_flag_dev || g_tsub_subseq_flag_pin
       || g_hydro_eval_wk_dev || g_hydro_eval_wk_pin
       || tsub_prune_scratch_has_storage()
#if defined(TRANSPORT_SUBCYCLE) && defined(KOKKOS_ENABLE_CUDA)
       || g_tsub_hbm_p || g_tsub_hbm_c
#endif
       ) {
        hydro_substep_release_fence_checked(g_substep_dev_cache_release_lbl, "hydro_substep_host_cache_release");
        hydro_substep_dev_csr_free_unfenced();
        if(g_tsub_subseq_in_use == 0) {tsub_subseq_scratch_free_unfenced();}
        if(g_hydro_eval_wk_in_use == 0) {hydro_eval_wk_free_unfenced();}
        if(g_tsub_prune_in_use == 0) {tsub_prune_scratch_free_unfenced();}
#if defined(TRANSPORT_SUBCYCLE) && defined(KOKKOS_ENABLE_CUDA)
        tsub_hbm_free_unfenced();
#endif
    }
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    hydro_substep_cells_release(false, /*free_dev_pool=*/true);
    hydro_substep_host_buffers_free();
#endif
}

int hydro_substep_default_space_is_host(void)
{
    return gizmo_gpu_default_space_is_host() ? 1 : 0;
}

void hydro_substep_dev_cache_set_defer_out_dl(int defer)
{
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    g_substep_defer_out_dl = (defer != 0) ? 1 : 0;
#else
    (void)defer;
#endif
}

int hydro_substep_dev_cache_check_deferred_error(void)
{
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    const int had_deferred = g_substep_dev_out_inflight
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
                          || g_substep_first_geom_inflight
#endif
                          ;
    if(had_deferred) {
        g_substep_dev_out_inflight = 0;
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
        g_substep_first_geom_inflight = 0;
#endif
        return gizmo_gpu_check_last_error("hydro_substep_deferred_kernel", g_substep_dev_out_rows);
    }
#endif
    return 0;
}

int hydro_substep_dev_cache_note_stream_fenced(void)
{
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    ghost_plan_device_recv_fenced();
    g_substep_host_dyn_inflight = 0;
    g_substep_dev_recv_inflight = 0;
    return hydro_substep_dev_cache_check_deferred_error();
#else
    return 0;
#endif
}

int hydro_substep_dev_cache_is_cells_active(void)
{
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    return g_substep_dev_cells_active ? 1 : 0;
#else
    return 0;
#endif
}

#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
static int hydro_substep_gas_slots(int n_slots, int num_ghosts)
{
    const int gas_slots = N_gas + std::max(num_ghosts, 0);
    return gas_slots > 0 ? std::min(gas_slots, n_slots) : n_slots;
}

static bool hydro_substep_cells_pool_ready(int n_slots)
{
    return g_substep_dev_cells && g_substep_dev_cells_cap >= n_slots;
}

static bool hydro_substep_later_dense_work(int rows, long long total_rows, int span, int substeps)
{
    return span > 0 && (rows >= 2048 || transport_substep_resident_work(rows, substeps))
        && total_rows >= (span + 1LL) / 2;
}
#endif

#if defined(TSUB_RT_GPU_PIPELINE_ELIGIBLE) && !defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM)
static_assert(false, "TSUB_RT_GPU_PIPELINE_ELIGIBLE requires HYDRO_PAIR_SUBSTEP_CACHED_GEOM");
#endif
#if defined(TSUB_RT_GPU_PIPELINE_ELIGIBLE) && !defined(TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM)
static_assert(false, "TSUB_RT_GPU_PIPELINE_ELIGIBLE requires TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM");
#endif

#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
enum class FirstCompact { disabled, sparse, dense };

static FirstCompact hydro_substep_first_compact(int rows, int64_t pairs, int n_slots, int gas_slots,
                                                 int substeps, int later_rows, long long total_later_rows)
{
    if(rows <= 0 || n_slots <= 0 || hydro_substep_use_host_omp(rows, pairs, substeps)) {
        return FirstCompact::disabled;
    }
    const bool pools_ready = hydro_substep_cells_pool_ready(n_slots)
        && g_substep_dev_geom_cells && g_substep_dev_geom_cap >= n_slots;
#ifdef TSUB_RT_GPU_PIPELINE_ELIGIBLE
    /* On discrete HBM, keep every active RT rank (warm or cold pool, any substep count)
     * in first-compact mode when headroom permits so small/single-round ranks never set
     * flags[need_full] and force all peers out of compact restore_delta into a full ghost refresh. */
    if(gizmo_particle_storage_device_reads_in_place()
       && !gizmo_gpu_memory_is_host_coherent()) {
        const size_t cells_need = hydro_substep_cells_pool_ready(n_slots)
            ? 0 : (size_t)n_slots * sizeof(struct transport_substep_cell_compact);
        const size_t geom_need = (g_substep_dev_geom_cells && g_substep_dev_geom_cap >= n_slots)
            ? 0 : (size_t)n_slots * sizeof(struct transport_substep_cell_geom);
        if(pools_ready || gizmo_device_has_room(cells_need + geom_need, 0.5)) {
            return hydro_substep_first_sparse_eligible(rows, gas_slots)
                ? FirstCompact::sparse : FirstCompact::dense;
        }
        return FirstCompact::disabled;
    }
#endif
    // Cold allocation covers every slot. With warm pools a dense pack only visits gas and ghosts.
    const int span = pools_ready ? gas_slots : n_slots;
    const bool enough_rows = rows >= 2048 || transport_substep_resident_work(rows, substeps);
    if((enough_rows && 4LL * rows >= span)
       || hydro_substep_later_dense_work(later_rows, total_later_rows, span, substeps)) {
        return FirstCompact::dense;
    }
    if(pools_ready && hydro_substep_first_sparse_eligible(rows, gas_slots)) {
        return FirstCompact::sparse;
    }
    return FirstCompact::disabled;
}
#endif

int hydro_substep_dev_cache_needs_full_ghosts_early(int rows, int64_t pairs, int n_slots,
                                                    int num_ghosts, int substeps)
{
    if(rows <= 0) {return 0;}
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    if(gizmo_gpu_default_space_is_host() != 0) {return 1;}
    // Cell-level prefixes are unknown until level assignment. Use only guaranteed first-round work.
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    const int later_rows = 0;
#else
    const int later_rows = substeps > 1 ? rows : 0;
#endif
    const long long total_later_rows = (long long)later_rows * (substeps - 1);
    return hydro_substep_first_compact(rows, pairs, n_slots, hydro_substep_gas_slots(n_slots, num_ghosts),
                                       substeps, later_rows, total_later_rows) == FirstCompact::disabled;
#else
    (void)pairs; (void)n_slots; (void)num_ghosts; (void)substeps;
    return 1;
#endif
}

void hydro_substep_dev_cache_get_kick_views(int *n_csr_rows_out, int **dev_active_out,
                                            void **dev_out_out, int *dev_out_rows_out,
                                            void **dev_cells_out, int *dev_cells_slots_out,
                                            int *dev_cells_active_out,
                                            int *dev_cells_packed_out)
{
    if(n_csr_rows_out)      {*n_csr_rows_out      = g_substep_dev_csr_active ? g_substep_dev_csr_rows : 0;}
    if(dev_active_out)      {*dev_active_out      = g_substep_dev_csr_active ? transport_substep_device_active() : nullptr;}
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    if(dev_out_out)         {*dev_out_out         = g_substep_dev_cells_active ? (void *)g_substep_dev_out : nullptr;}
    if(dev_out_rows_out)    {*dev_out_rows_out    = g_substep_dev_cells_active ? g_substep_dev_out_rows : 0;}
    if(dev_cells_out)       {*dev_cells_out       = g_substep_dev_cells_active ? (void *)g_substep_dev_cells : nullptr;}
    if(dev_cells_slots_out) {*dev_cells_slots_out = g_substep_dev_cells_active ? g_substep_dev_cells_slots : 0;}
    if(dev_cells_active_out){*dev_cells_active_out= g_substep_dev_cells_active ? 1 : 0;}
    if(dev_cells_packed_out){*dev_cells_packed_out= (g_substep_dev_cells_active && g_substep_dev_cells_packed) ? 1 : 0;}
#else
    if(dev_out_out)         {*dev_out_out         = nullptr;}
    if(dev_out_rows_out)    {*dev_out_rows_out    = 0;}
    if(dev_cells_out)       {*dev_cells_out       = nullptr;}
    if(dev_cells_slots_out) {*dev_cells_slots_out = 0;}
    if(dev_cells_active_out){*dev_cells_active_out= 0;}
    if(dev_cells_packed_out){*dev_cells_packed_out= 0;}
#endif
}

#ifdef TRANSPORT_SUBSTEP_KICK_COMPACT_HBM
void hydro_substep_dev_cache_get_csr_views(const int64_t **offsets_out,
                                           const int64_t **pair_starts_out,
                                           const int **neighbors_out,
                                           int *csr_rows_out)
{
    if(offsets_out)     {*offsets_out     = g_substep_dev_csr_active ? transport_substep_device_offsets() : nullptr;}
    if(pair_starts_out) {*pair_starts_out = g_substep_dev_csr_active ? g_substep_dev_pair_starts : nullptr;}
    if(neighbors_out)   {*neighbors_out   = g_substep_dev_csr_active ? transport_substep_device_neighbors() : nullptr;}
    if(csr_rows_out)    {*csr_rows_out    = g_substep_dev_csr_active ? g_substep_dev_csr_rows : 0;}
}
#endif

int hydro_substep_dev_staging_is_warm(int n_act, int64_t n_pairs)
{
    if(n_act <= 0) {return 1;}
    if(!gizmo_particle_storage_device_reads_in_place()) {return 0;}
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    if(!g_substep_dev_out || g_substep_dev_out_alloc_cap < n_act) {return 0;}
#endif
    const auto &native = gizmo_sym_neighbor_list_device;
    const bool native_ready = (native.offsets && native.d_active
                               && (native.neighbors || n_pairs == 0)
                               && native.num_active == n_act && native.total_pairs == n_pairs);
    if(native_ready) {return 1;}
    if(!g_substep_dev_offsets || !g_substep_dev_active || g_substep_dev_csr_rows_cap < n_act) {return 0;}
    if(n_pairs > 0 && (!g_substep_dev_neighbors || g_substep_dev_csr_pairs_cap < n_pairs)) {return 0;}
    return 1;
}

void hydro_substep_dev_cache_acquire(int n_slots, int num_ghosts, long long total_later_rows,
                                     int n_rows_all, int64_t n_pairs_all,
                                     int n_rows_later,
                                     const int *active_host,
                                     const int64_t *offsets_host,
                                     const int *neighbors_host,
                                     int *neighbors_device,
                                     int64_t n_pairs_later,
                                     size_t prior_cache_bytes)
{
    hydro_substep_dev_cache_release();
    if(gizmo_gpu_default_space_is_host() != 0 || (n_rows_all <= 0 && n_rows_later <= 0)) {return;}
    /* Pre-allocate the outer release fence label before publishing any CSR or compact buffers
     * so teardown/controlled-stop release under host OOM never throws constructing a std::string. */
    try {
        if(g_substep_dev_cache_release_lbl.empty()) {
            g_substep_dev_cache_release_lbl.assign("hydro_substep_dev_cache_release");
        }
        if(g_substep_release_recover_lbl.empty()) {
            g_substep_release_recover_lbl.assign("hydro_substep_release_recover");
        }
    } catch(...) {
        return;
    }
    struct AcqGuard {
        int &flag;
        explicit AcqGuard(int &f) : flag(f) { flag = 1; }
        ~AcqGuard() { flag = 0; }
    } acq_guard(g_substep_dev_pool_acquiring);
    struct UploadedCsrGuard {
        ~UploadedCsrGuard() {g_substep_uploaded_neighbors = nullptr;}
    } uploaded_csr_guard;
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    /* Pre-allocate release fence labels before activating any device cache so cleanup
     * paths under host memory exhaustion never throw constructing a std::string. */
    try {
        if(g_substep_cells_release_lbl.empty()) {
            g_substep_cells_release_lbl.assign("hydro_substep_cells_release");
        }
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
        if(g_substep_first_geom_release_lbl.empty()) {
            g_substep_first_geom_release_lbl.assign("hydro_substep_first_geom_release");
        }
        if(g_substep_first_wk_kernel_lbl.empty()) {
            g_substep_first_wk_kernel_lbl.assign("hydro_substep_wakeup_only_kernel");
        }
        if(g_substep_first_wk_fence_lbl.empty()) {
            g_substep_first_wk_fence_lbl.assign("hydro_substep_wakeup_only_fence");
        }
#endif
    } catch(...) {
        return;
    }
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    if(!g_substep_direct_gh_labels_ready) {
        try {
            g_substep_flush_gh_err_lbl.assign("hydro_substep_flush_gh_err");
            g_substep_flush_gh_reuse_lbl.assign("hydro_substep_flush_gh_reuse");
            g_substep_flush_gh_dl_lbl.assign("hydro_substep_flush_gh_dl");
            g_substep_direct_gh_reuse_lbl.assign("hydro_substep_direct_gh_reuse");
            g_substep_direct_gh_err_lbl.assign("hydro_substep_direct_gh_err");
            g_substep_pack_gh_dev_lbl.assign("hydro_substep_pack_ghost_wire_dev");
            g_substep_pack_gh_dev_fence_lbl.assign("hydro_substep_pack_ghost_wire_fence");
            g_substep_unpack_gh_dev_lbl.assign("hydro_substep_scatter_ghost_wire_dev");
            g_substep_drain_gh_dev_lbl.assign("hydro_substep_drain_ghost_recv_dev");
            g_substep_direct_gh_labels_ready = 1;
        } catch(...) {
            g_substep_direct_gh_labels_ready = 0;
        }
    }
#endif
#endif

    /* Stage 1 (rank-local, O(csr_rows + csr_pairs)): Frozen CSR in device HBM.
     * Prefer staging the full active CSR [0..n_rows_all) so sub-step 0 and all later
     * sub-steps (which consume the exact prefix [0..n_rows_later)) share one HBM copy;
     * fall back to the later-only prefix if full CSR does not fit in HBM. */
    const int64_t *pair_starts_host = transport_subcycle_pair_starts();
    const auto &native = gizmo_sym_neighbor_list_device;
    bool device_sorted = (pair_starts_host == nullptr)
        && (g_substep_uploaded_sorted_rows == n_rows_all)
        && (g_substep_uploaded_neighbors != nullptr)
        && (g_substep_uploaded_neighbors == (neighbors_device ? neighbors_device : neighbors_host))
        && (g_substep_uploaded_pairs == n_pairs_all)
        && g_substep_dev_offsets && g_substep_dev_active && g_substep_dev_offsets_have_starts
        && g_substep_dev_csr_rows_cap >= n_rows_all;
    if(!device_sorted && transport_subcycle_rows_sorted_on_device()) {
        /* Device-only sorted rows are authoritative but uploaded-CSR reuse metadata was
         * cleared or mismatched: materialize sorted host arrays before continuing so
         * borrow_rows can never silently alias unsorted native.d_active/native.offsets. */
        if(!transport_subcycle_require_host_rows() || !gizmo_sym_active_indices) {return;}
        active_host = gizmo_sym_active_indices;
        offsets_host = gizmo_sym_csr_offsets();
        pair_starts_host = transport_subcycle_pair_starts();
    }
    const bool has_pair_starts = (pair_starts_host != nullptr) || device_sorted;
    const bool borrow_rows = !has_pair_starts && !transport_subcycle_rows_sorted_on_device()
                          && neighbors_device && neighbors_device == native.neighbors
                          && native.d_active && native.offsets
                          && native.num_active == n_rows_all && native.total_pairs == n_pairs_all;
    g_substep_dev_pair_starts = nullptr;
#if defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(TRANSPORT_SUBCYCLE)
    g_tsub_grad_row_split.invalidate();
#endif
    int csr_rows = n_rows_later;
    int64_t csr_pairs = n_pairs_later;
    auto has_room_or_trim_pool = [&](size_t need_b, double frac) -> bool {
        if(need_b == 0) {return true;}
        if(gizmo_device_has_room(need_b, frac)) {return true;}
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
        bool have_pool = (g_substep_dev_cells != nullptr);
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
        have_pool = have_pool || (g_substep_dev_geom_cells != nullptr)
                              || (!g_substep_first_wakeup_live && hydro_substep_first_has_wakeup_dev_pool());
#endif
        if(have_pool && hydro_substep_drop_idle_pool_checked("hydro_substep_acquire_trim_pool")) {
            return (gizmo_device_has_room(need_b, frac) != 0);
        }
#endif
        return false;
    };
    const auto offsets_bytes = [has_pair_starts](int rows) {
        return ((1u + (has_pair_starts ? 1u : 0u)) * (size_t)rows + 1u) * sizeof(int64_t);
    };
    const auto need_csr_rows = [has_pair_starts, borrow_rows](int rows) {
        return !borrow_rows && (!g_substep_dev_offsets || !g_substep_dev_active || g_substep_dev_csr_rows_cap < rows
            || (has_pair_starts && !g_substep_dev_offsets_have_starts));
    };
    auto csr_inc_bytes = [&](int want_rows, int64_t want_pairs) -> size_t {
        size_t b = 0;
        if(need_csr_rows(want_rows)) {
            b += offsets_bytes(want_rows) + (size_t)want_rows * sizeof(int);
        }
        if(!neighbors_device && (!g_substep_dev_neighbors || g_substep_dev_csr_pairs_cap < want_pairs)) {
            b += (size_t)((want_pairs > 0) ? want_pairs : 1) * sizeof(int);
        }
        return b;
    };
    auto has_room_for_csr = [&](int want_rows, int64_t want_pairs, double frac) -> bool {
        size_t inc_b = csr_inc_bytes(want_rows, want_pairs);
        if(inc_b == 0 || gizmo_device_has_room(inc_b, frac)) {return true;}
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
        bool have_pool = (g_substep_dev_cells != nullptr);
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
        have_pool = have_pool || (g_substep_dev_geom_cells != nullptr)
                              || (!g_substep_first_wakeup_live && hydro_substep_first_has_wakeup_dev_pool());
#endif
        if(have_pool && hydro_substep_drop_idle_pool_checked("hydro_substep_acquire_trim_pool")) {
            /* Trim also releases idle retained CSR arrays, so recompute incremental bytes post-trim. */
            inc_b = csr_inc_bytes(want_rows, want_pairs);
            return (inc_b == 0 || gizmo_device_has_room(inc_b, frac) != 0);
        }
#endif
        return false;
    };
    /* prior_cache_bytes are already allocated on device and reflected in live free HBM;
     * check only the incremental CSR allocation against available device headroom. */
    (void)prior_cache_bytes;
    if(n_rows_all > 0) {
        const bool worth_full_csr = (n_rows_later > 0) || !hydro_substep_use_host_omp(n_rows_all, n_pairs_all, All.Transport_Subcycle_N);
        if(worth_full_csr && has_room_for_csr(n_rows_all, n_pairs_all, 0.5)) {
            csr_rows  = n_rows_all;
            csr_pairs = n_pairs_all;
        }
    }
    if(csr_rows <= 0 || (has_pair_starts && csr_rows != n_rows_all)) {return;}

    const size_t off_bytes = ((size_t)csr_rows + 1u) * sizeof(int64_t);
    const size_t start_bytes = pair_starts_host ? (size_t)csr_rows * sizeof(int64_t) : 0;
    const size_t ngb_bytes = (size_t)((csr_pairs > 0) ? csr_pairs : 1) * sizeof(int);
    const size_t act_bytes = (size_t)csr_rows * sizeof(int);

    /* Reuse retained CSR device pool when capacity already suffices (eliminating per-step
     * hipMalloc/hipFree round-trips). Separate capacity checks for row vs pair arrays allow
     * independent grow-only retention capped at GIZMO_SUBSTEP_CSR_RETAIN_CAP_BYTES. */
    bool need_rows_alloc  = need_csr_rows(csr_rows);
    bool need_pairs_alloc = (!neighbors_device && (!g_substep_dev_neighbors || g_substep_dev_csr_pairs_cap < csr_pairs));
    if(need_rows_alloc || need_pairs_alloc) {
        /* Previous hydro_substep_dev_cache_release() already fenced if CSR was active;
         * release any undersized arrays before checking headroom so their bytes count as free. */
        if(need_rows_alloc) {
            if(g_substep_dev_active)  {gizmo_gpu_free_device_unfenced(g_substep_dev_active);  g_substep_dev_active = nullptr;}
            if(g_substep_dev_offsets) {gizmo_gpu_free_device_unfenced(g_substep_dev_offsets); g_substep_dev_offsets = nullptr;}
            g_substep_dev_csr_rows_cap = 0;
        }
        if(need_pairs_alloc) {
            if(g_substep_dev_neighbors) {gizmo_gpu_free_device_unfenced(g_substep_dev_neighbors); g_substep_dev_neighbors = nullptr;}
            g_substep_uploaded_neighbors = nullptr;
            g_substep_dev_csr_pairs_cap = 0;
        }
        int alloc_rows_cap = csr_rows;
        int64_t alloc_pairs_cap = (csr_pairs > 0) ? csr_pairs : 1;
        if(need_rows_alloc) {
            const int64_t grow_r = (int64_t)csr_rows + ((int64_t)csr_rows >> 3);
            if(grow_r > csr_rows && grow_r <= (int64_t)INT_MAX) {alloc_rows_cap = (int)grow_r;}
        }
        if(need_pairs_alloc && csr_pairs > 0) {
            const int64_t grow_p = csr_pairs + (csr_pairs >> 3);
            if(grow_p > csr_pairs) {alloc_pairs_cap = grow_p;}
        }
        size_t alloc_off_b = offsets_bytes(alloc_rows_cap);
        size_t alloc_act_b = (size_t)alloc_rows_cap * sizeof(int);
        size_t alloc_ngb_b = (size_t)alloc_pairs_cap * sizeof(int);
        /* Do not push the retained pool over GIZMO_SUBSTEP_CSR_RETAIN_CAP_BYTES via headroom alone. */
        const size_t kept_b = hydro_substep_dev_csr_pool_bytes();
        const size_t grow_inc_b = (need_rows_alloc ? (alloc_off_b + alloc_act_b) : 0)
                                + (need_pairs_alloc ? alloc_ngb_b : 0);
        if(kept_b + grow_inc_b > GIZMO_SUBSTEP_CSR_RETAIN_CAP_BYTES) {
            alloc_rows_cap  = csr_rows;
            alloc_pairs_cap = (csr_pairs > 0) ? csr_pairs : 1;
            alloc_off_b = offsets_bytes(csr_rows);
            alloc_act_b = act_bytes;
            alloc_ngb_b = ngb_bytes;
        }
        if(!has_room_for_csr(alloc_rows_cap, alloc_pairs_cap, 0.5)) {
            /* Retry with exact non-overallocated size if headroom tipped over device room. */
            alloc_rows_cap  = csr_rows;
            alloc_pairs_cap = (csr_pairs > 0) ? csr_pairs : 1;
            alloc_off_b = offsets_bytes(csr_rows);
            alloc_act_b = act_bytes;
            alloc_ngb_b = ngb_bytes;
            if(!has_room_for_csr(alloc_rows_cap, alloc_pairs_cap, 0.5)) {return;}
        }
        /* Recompute exact byte sizes in case has_room_for_csr() trimmed an idle retained array. */
        need_rows_alloc  = need_csr_rows(csr_rows);
        need_pairs_alloc = (!neighbors_device && (!g_substep_dev_neighbors || g_substep_dev_csr_pairs_cap < csr_pairs));
        if(!need_rows_alloc) {alloc_rows_cap = csr_rows; alloc_off_b = offsets_bytes(csr_rows); alloc_act_b = act_bytes;}
        if(!need_pairs_alloc) {alloc_pairs_cap = (csr_pairs > 0) ? csr_pairs : 1; alloc_ngb_b = ngb_bytes;}
        for(int attempt = 0; attempt < 2; attempt++) {
            const bool cur_need_rows  = need_csr_rows(csr_rows);
            const bool cur_need_pairs = (!neighbors_device && (!g_substep_dev_neighbors || g_substep_dev_csr_pairs_cap < csr_pairs));
            if(cur_need_rows) {
                g_substep_dev_offsets = (int64_t *) gizmo_gpu_alloc_device(alloc_off_b, "tsub_dev_offsets");
                g_substep_dev_active  = (int *)     gizmo_gpu_alloc_device(alloc_act_b, "tsub_dev_active");
                g_substep_dev_offsets_have_starts = (pair_starts_host != nullptr);
                if(g_substep_dev_offsets && g_substep_dev_active) {g_substep_dev_csr_rows_cap = alloc_rows_cap;}
            }
            if(cur_need_pairs) {
                g_substep_dev_neighbors = (int *) gizmo_gpu_alloc_device(alloc_ngb_b, "tsub_dev_neighbors");
                if(g_substep_dev_neighbors) {g_substep_dev_csr_pairs_cap = alloc_pairs_cap;}
            }
            if((borrow_rows || (g_substep_dev_offsets && g_substep_dev_active && g_substep_dev_csr_rows_cap >= csr_rows))
               && (neighbors_device || (g_substep_dev_neighbors && g_substep_dev_csr_pairs_cap >= csr_pairs))) {break;}
            hydro_substep_dev_csr_free_unfenced();
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
            bool have_idle_pool = (g_substep_dev_cells != nullptr);
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
            have_idle_pool = have_idle_pool || (g_substep_dev_geom_cells != nullptr)
                                            || (!g_substep_first_wakeup_live && hydro_substep_first_has_wakeup_dev_pool());
#endif
            if(attempt == 0 && have_idle_pool && hydro_substep_drop_idle_pool_checked("hydro_substep_csr_retry_trim_pool")) {
                alloc_rows_cap  = csr_rows;
                alloc_pairs_cap = (csr_pairs > 0) ? csr_pairs : 1;
                alloc_off_b = offsets_bytes(csr_rows);
                alloc_act_b = act_bytes;
                alloc_ngb_b = ngb_bytes;
                continue;
            }
#endif
            hydro_substep_dev_cache_release();
            return;
        }
    }
    {
        struct gizmo_gpu_copy_region csr_regions[5];
        int n_reg = 0;
        const bool reuse_neighbors = g_substep_uploaded_neighbors && g_substep_uploaded_neighbors == (neighbors_device ? neighbors_device : neighbors_host)
                                  && g_substep_uploaded_pairs == csr_pairs;
        const bool reuse_sorted = reuse_neighbors && has_pair_starts
                               && g_substep_uploaded_sorted_rows == csr_rows && !need_rows_alloc;
        if(!borrow_rows && (!reuse_neighbors || (has_pair_starts && !reuse_sorted) || need_rows_alloc)) {
            if(csr_rows > 0 && !active_host) {
                if(!transport_subcycle_require_host_rows() || !gizmo_sym_active_indices) {
                    hydro_substep_dev_cache_release();
                    return;
                }
                active_host = gizmo_sym_active_indices;
                offsets_host = gizmo_sym_csr_offsets();
                pair_starts_host = transport_subcycle_pair_starts();
            }
            csr_regions[n_reg++] = {g_substep_dev_offsets, offsets_host, off_bytes};
            csr_regions[n_reg++] = {g_substep_dev_active, active_host, act_bytes};
        }
        if(pair_starts_host && !reuse_sorted) {
            csr_regions[n_reg++] = {g_substep_dev_offsets + csr_rows + 1, pair_starts_host, (size_t)csr_rows * sizeof(int64_t)};
        }
        if(csr_pairs > 0 && !reuse_neighbors && !neighbors_device) {
            csr_regions[n_reg++] = {g_substep_dev_neighbors, neighbors_host, (size_t)csr_pairs * sizeof(int)};
        }
#if defined(TRANSPORT_SUBSTEP_COMPACT_HBM) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
        const bool csr_uploaded = (n_reg == 0) || gizmo_gpu_copy_to_device_staged_batch(csr_regions, n_reg);
        if(!csr_uploaded) {
            hydro_substep_dev_cache_release();
            return;
        }
        /* GPU long-row compaction directly from device d_offsets[0..csr_rows] with per-class
         * prefix counts in a 17-int pinned D2H (zero host offsets_host scan, zero H2D upload). */
        g_substep_long_ids_valid = false;
        g_substep_long_host_synced = false;
        if(g_substep_long_meta_pending_sync) {hydro_substep_long_finalize_meta(false);}
        g_substep_dev_long_n_bounds = 0;
        g_substep_long_ids.clear();
        const int64_t *d_off_long = borrow_rows ? native.offsets : g_substep_dev_offsets;
        if(!gizmo_gpu_default_space_is_host() && d_off_long != nullptr) {
            struct LongBounds {
                int n;
                int row[17];
            } lb = {};
            lb.n = transport_subcycle_level_row_bounds(lb.row, 17, csr_rows);
            if(lb.n <= 0) {lb.n = 1; lb.row[0] = csr_rows;}
            constexpr bool long_pin_dev_ok =
                Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
            bool meta_ok = (g_substep_pin_long_meta != nullptr
                            && (long_pin_dev_ok || g_substep_dev_long_meta != nullptr));
            if(!meta_ok) {
                if(!long_pin_dev_ok && !g_substep_dev_long_meta) {
                    g_substep_dev_long_meta = (int *)gizmo_gpu_alloc_device(17 * sizeof(int), "tsub_dev_long_meta");
                }
                if(!g_substep_pin_long_meta) {
                    g_substep_pin_long_meta = (int *)gizmo_gpu_alloc_pinned_host(17 * sizeof(int), "tsub_pin_long_meta");
                }
                meta_ok = (g_substep_pin_long_meta != nullptr
                           && (long_pin_dev_ok || g_substep_dev_long_meta != nullptr));
            }
            if(meta_ok) {
                using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                using DevInt = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>;
                using PinInt = Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>;
                const Kokkos::DefaultExecutionSpace exec;
                int *d_meta = long_pin_dev_ok ? g_substep_pin_long_meta : g_substep_dev_long_meta;
                const bool one_pass = (g_substep_dev_long_ids != nullptr && g_substep_dev_long_cap >= (size_t)csr_rows);
                int *d_long_out = one_pass ? g_substep_dev_long_ids : nullptr;
                bool gpu_long_ok = false;
                try {
                    if constexpr (long_pin_dev_ok) {
                        memset(g_substep_pin_long_meta, 0, 17 * sizeof(int));
                    } else {
                        Kokkos::deep_copy(exec, DevInt(d_meta, 17), 0);
                    }
                    Kokkos::parallel_scan("tsub_long_rows_scan", Kokkos::RangePolicy<>(exec, 0, csr_rows),
                        KOKKOS_LAMBDA(const int aa, int &running, const bool final) {
                            const int is_long = (d_off_long[aa + 1] - d_off_long[aa] > transport_flux_serial_degree) ? 1 : 0;
                            if(final) {
                                const int w = running;
                                const int w_after = w + is_long;
                                if(is_long && d_long_out) {d_long_out[w] = aa;}
                                for(int bk = 0; bk < lb.n; ++bk) {
                                    if(aa + 1 == lb.row[bk]) {d_meta[bk] = w_after;}
                                }
                            }
                            running += is_long;
                        });
                    if constexpr (!long_pin_dev_ok) {
                        Kokkos::deep_copy(exec, PinInt(g_substep_pin_long_meta, 17), DevInt(d_meta, 17));
                    }
                    if(one_pass) {
                        /* Warm one-pass path: defer the metadata readback fence into the immediately
                         * following pack_first stream sync (or lazy first-use drain) to eliminate F1. */
                        gpu_long_ok = !tsub_check_launch_error_unfenced("tsub_long_rows_scan", csr_rows);
                    } else {
                        exec.fence("tsub_long_rows_meta_fence");
                        gpu_long_ok = !gizmo_gpu_check_last_error("tsub_long_rows_scan", csr_rows, 0);
                    }
                } catch(...) {
                    try {exec.fence("tsub_long_rows_err");} catch(...) {}
                    gpu_long_ok = false;
                }
                if(gpu_long_ok) {
                    if(one_pass) {
                        g_substep_dev_long_n_bounds = lb.n;
                        for(int bk = 0; bk < lb.n; ++bk) {
                            g_substep_dev_long_bound_rows[bk] = lb.row[bk];
                            g_substep_dev_long_bound_cnt[bk]  = 0;
                        }
                        g_substep_long_pending_rows = csr_rows;
                        g_substep_long_meta_pending_sync = true;
                        g_substep_long_ids_valid = true;
                        g_substep_long_host_synced = false;
                    } else {
                    const int n_long = g_substep_pin_long_meta[lb.n - 1];
                    if(n_long == 0) {
                        g_substep_dev_long_n_bounds = lb.n;
                        for(int bk = 0; bk < lb.n; ++bk) {
                            g_substep_dev_long_bound_rows[bk] = lb.row[bk];
                            g_substep_dev_long_bound_cnt[bk]  = g_substep_pin_long_meta[bk];
                        }
                        g_substep_long_ids_valid = true;
                        g_substep_long_host_synced = true;
                    } else {
                        if((size_t)n_long > g_substep_dev_long_cap
                           && gizmo_device_has_room((size_t)n_long * sizeof(int), 0.5)) {
                            if(g_substep_dev_long_ids) {gizmo_gpu_free_device_unfenced(g_substep_dev_long_ids);}
                            g_substep_dev_long_ids = (int *)gizmo_gpu_alloc_device((size_t)n_long * sizeof(int), "tsub_dev_long_ids");
                            g_substep_dev_long_cap = g_substep_dev_long_ids ? (size_t)n_long : 0;
                        }
                        if(g_substep_dev_long_ids && g_substep_dev_long_cap >= (size_t)n_long) {
                            int *d_out2 = g_substep_dev_long_ids;
                            bool fill_ok = false;
                            try {
                                Kokkos::parallel_scan("tsub_long_rows_fill", Kokkos::RangePolicy<>(exec, 0, csr_rows),
                                    KOKKOS_LAMBDA(const int aa, int &running, const bool final) {
                                        const int is_long = (d_off_long[aa + 1] - d_off_long[aa] > transport_flux_serial_degree) ? 1 : 0;
                                        if(final && is_long) {d_out2[running] = aa;}
                                        running += is_long;
                                    });
                                fill_ok = !tsub_check_launch_error_unfenced("tsub_long_rows_fill", csr_rows);
                            } catch(...) {
                                try {exec.fence("tsub_long_rows_fill_err");} catch(...) {}
                                fill_ok = false;
                            }
                            if(fill_ok) {
                                g_substep_dev_long_n_bounds = lb.n;
                                for(int bk = 0; bk < lb.n; ++bk) {
                                    g_substep_dev_long_bound_rows[bk] = lb.row[bk];
                                    g_substep_dev_long_bound_cnt[bk]  = g_substep_pin_long_meta[bk];
                                }
                                g_substep_long_ids_valid = true;
                                g_substep_long_host_synced = false;
                            }
                        }
                    }
                    }
                }
            }
        }
#else
        const bool csr_uploaded = gizmo_gpu_copy_to_device_staged_batch(csr_regions, n_reg);
        if(!csr_uploaded) {
            hydro_substep_dev_cache_release();
            return;
        }
#endif
    }
    g_substep_uploaded_neighbors = nullptr;
    g_substep_dev_pair_starts = has_pair_starts ? g_substep_dev_offsets + csr_rows + 1 : nullptr;
    g_substep_borrowed_neighbors = neighbors_device;
    g_substep_borrowed_active = borrow_rows ? native.d_active : nullptr;
    g_substep_borrowed_offsets = borrow_rows ? native.offsets : nullptr;
    g_substep_dev_csr_rows   = csr_rows;
    g_substep_dev_csr_pairs  = csr_pairs;
    g_substep_dev_csr_active = 1;

#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    /* Stage 2: compact cells use the full slot index space. A resident pool
     * only needs packing over gas and ghosts. */
    const int n_gas_slots = hydro_substep_gas_slots(n_slots, num_ghosts);
    const int later_span = hydro_substep_cells_pool_ready(n_slots) ? n_gas_slots : n_slots;
    const bool want_later_compact = hydro_substep_later_dense_work(
        n_rows_later, total_later_rows, later_span, All.Transport_Subcycle_N);
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    const FirstCompact first = hydro_substep_first_compact(n_rows_all, n_pairs_all, n_slots, n_gas_slots,
        All.Transport_Subcycle_N, n_rows_later, total_later_rows);
    const bool want_first_compact = first != FirstCompact::disabled
        && csr_rows >= n_rows_all && csr_pairs >= n_pairs_all;
    const int first_sparse_only = want_first_compact && first == FirstCompact::sparse;
#else
    const bool want_first_compact = false;
    const int first_sparse_only = 0;
#endif
    if(!want_first_compact && !want_later_compact) {
        return;
    }
    const int out_rows = want_first_compact ? n_rows_all : n_rows_later;
    /* On sparse-only steps, bound ghost staging by touched pairs (capped at 16384) instead
     * of the full imported ghost pool; larger direct ghost batches chunk cleanly. */
    const int64_t gh_avail = (num_ghosts > 0) ? (int64_t)num_ghosts : 0;
    const int64_t later_pairs_lim = (n_pairs_later > 0) ? n_pairs_later : 0;
    const int64_t sparse_gh_lim = (gh_avail < later_pairs_lim) ? gh_avail : later_pairs_lim;
    const int gh_budget = first_sparse_only
        ? (int)((sparse_gh_lim < 16384) ? sparse_gh_lim : 16384)
        : (int)gh_avail;
    const int dyn_cap  = (n_rows_later > 0) ? (csr_rows + gh_budget) : 1;
    const size_t dyn_bytes   = (size_t)(dyn_cap > 0 ? dyn_cap : 1) * sizeof(struct transport_substep_cell_dyn);
    const size_t out_bytes   = (size_t)out_rows * sizeof(struct transport_substep_out);
    if(g_substep_dev_cells != nullptr && g_substep_dev_cells_cap < n_slots) {
        /* Free an undersized idle pool before the room check so we do not double-count it.
         * Already fenced at acquire entry; use unfenced free to avoid an unguarded fence throw. */
        gizmo_gpu_free_device_unfenced(g_substep_dev_cells);
        g_substep_dev_cells = nullptr;
        g_substep_dev_cells_cap = 0;
    }
    if(g_substep_dev_dyn != nullptr && g_substep_dev_dyn_alloc_cap < dyn_cap) {
        gizmo_gpu_free_device_unfenced(g_substep_dev_dyn);
        g_substep_dev_dyn = nullptr;
        g_substep_dev_dyn_alloc_cap = 0;
    }
    if(g_substep_dev_out != nullptr && g_substep_dev_out_alloc_cap < out_rows) {
        gizmo_gpu_free_device_unfenced(g_substep_dev_out);
        g_substep_dev_out = nullptr;
        g_substep_dev_out_alloc_cap = 0;
    }
    const bool reuse_cells   = (g_substep_dev_cells != nullptr && g_substep_dev_cells_cap >= n_slots);
    const bool reuse_dyn     = (g_substep_dev_dyn != nullptr && g_substep_dev_dyn_alloc_cap >= dyn_cap);
    const bool reuse_out     = (g_substep_dev_out != nullptr && g_substep_dev_out_alloc_cap >= out_rows);
    const size_t dyn_need_b  = reuse_dyn ? 0 : dyn_bytes;
    const size_t out_need_b  = reuse_out ? 0 : out_bytes;
    int cells_alloc_cap      = n_slots;
    if(!reuse_cells) {
        const int padded = (n_slots <= INT_MAX - (n_slots >> 4) - 256) ? (n_slots + (n_slots >> 4) + 256) : n_slots;
        const size_t padded_b = (size_t)padded * sizeof(struct transport_substep_cell_compact);
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
        const size_t geom_reserve_b =
            (g_substep_dev_geom_cells != nullptr && g_substep_dev_geom_cap >= n_slots)
                ? ((size_t)g_substep_dev_geom_cap * sizeof(struct transport_substep_cell_geom))
                : (want_first_compact ? ((size_t)n_slots * sizeof(struct transport_substep_cell_geom)) : 0);
#else
        const size_t geom_reserve_b = 0;
#endif
        const size_t dyn_reserve_b = reuse_dyn
            ? ((size_t)g_substep_dev_dyn_alloc_cap * sizeof(struct transport_substep_cell_dyn)) : dyn_bytes;
        const size_t out_reserve_b = reuse_out
            ? ((size_t)g_substep_dev_out_alloc_cap * sizeof(struct transport_substep_out)) : out_bytes;
        if(padded_b + geom_reserve_b + dyn_reserve_b + out_reserve_b <= GIZMO_SUBSTEP_DEV_POOL_CAP_BYTES
           && gizmo_device_has_room(padded_b + dyn_need_b + out_need_b, 0.5)) {
            cells_alloc_cap = padded;
        }
    }
    const size_t cells_bytes = (size_t)cells_alloc_cap * sizeof(struct transport_substep_cell_compact);
    const size_t cells_need_b = reuse_cells ? 0 : cells_bytes;
    if(!gizmo_device_has_room(cells_need_b + dyn_need_b + out_need_b, 0.5)) {
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
        /* If an idle geometry pool is held from a prior step, try releasing it first before declining. */
        if(!want_first_compact && g_substep_dev_geom_cells != nullptr) {
            gizmo_gpu_free_device_unfenced(g_substep_dev_geom_cells);
            g_substep_dev_geom_cells = nullptr;
            g_substep_dev_geom_cap = 0;
        }
        if(!gizmo_device_has_room(cells_need_b + dyn_need_b + out_need_b, 0.5)) {
            hydro_substep_cells_release(false, /*free_dev_pool=*/true);
            return;
        }
#else
        hydro_substep_cells_release(false, /*free_dev_pool=*/true);
        return;
#endif
    }
    if(!reuse_cells) {
        g_substep_dev_cells = (struct transport_substep_cell_compact *) gizmo_gpu_alloc_device(cells_bytes, "tsub_dev_cells");
        if(g_substep_dev_cells) {
            g_substep_dev_cells_cap = cells_alloc_cap;
        } else if(cells_alloc_cap > n_slots) {
            const size_t exact_b = (size_t)n_slots * sizeof(struct transport_substep_cell_compact);
            g_substep_dev_cells = (struct transport_substep_cell_compact *) gizmo_gpu_alloc_device(exact_b, "tsub_dev_cells");
            if(g_substep_dev_cells) {g_substep_dev_cells_cap = n_slots;}
        }
    }
    const bool defer_host_staging = (gizmo_particle_storage_is_device_resident() != 0
                                     && !gizmo_gpu_default_space_is_host());
    if(!reuse_dyn && !defer_host_staging) {
        g_substep_dev_dyn = (struct transport_substep_cell_dyn *) gizmo_gpu_alloc_device(dyn_bytes, "tsub_dev_dyn");
        if(g_substep_dev_dyn) {g_substep_dev_dyn_alloc_cap = dyn_cap;}
    }
    if(!reuse_out) {
        g_substep_dev_out = (struct transport_substep_out *) gizmo_gpu_alloc_device(out_bytes, "tsub_dev_out");
        if(g_substep_dev_out) {g_substep_dev_out_alloc_cap = out_rows;}
    }
    if(!defer_host_staging) {
        if(!g_substep_host_dyn || g_substep_host_dyn_cap < dyn_cap) {
            if(g_substep_host_dyn) {
                if(g_substep_host_dyn_pinned) {gizmo_gpu_free_pinned_host(g_substep_host_dyn);}
                else                          {free(g_substep_host_dyn);}
                g_substep_host_dyn = nullptr; g_substep_host_dyn_pinned = 0; g_substep_host_dyn_cap = 0;
            }
            g_substep_host_dyn = (struct transport_substep_cell_dyn *) gizmo_gpu_alloc_pinned_host(dyn_bytes, "tsub_host_dyn");
            if(g_substep_host_dyn) {g_substep_host_dyn_pinned = 1; g_substep_host_dyn_cap = dyn_cap;}
            else {
                g_substep_host_dyn = (struct transport_substep_cell_dyn *) malloc(dyn_bytes);
                if(g_substep_host_dyn) {g_substep_host_dyn_cap = dyn_cap;}
            }
        }
        if(!g_substep_host_out || g_substep_host_out_cap < out_rows) {
            if(g_substep_host_out) {
                if(g_substep_host_out_pinned) {gizmo_gpu_free_pinned_host(g_substep_host_out);}
                else                          {free(g_substep_host_out);}
                g_substep_host_out = nullptr; g_substep_host_out_pinned = 0; g_substep_host_out_cap = 0;
            }
            g_substep_host_out = (struct transport_substep_out *) gizmo_gpu_alloc_pinned_host(out_bytes, "tsub_host_out");
            if(g_substep_host_out) {g_substep_host_out_pinned = 1; g_substep_host_out_cap = out_rows;}
            else {
                g_substep_host_out = (struct transport_substep_out *) malloc(out_bytes);
                if(g_substep_host_out) {g_substep_host_out_cap = out_rows;}
            }
        }
    }
    if(!g_substep_dev_cells || !g_substep_dev_out
       || (!defer_host_staging && (!g_substep_dev_dyn || !g_substep_host_dyn || !g_substep_host_out))) {
        hydro_substep_cells_release(false, /*free_dev_pool=*/true);
        return;
    }
    g_substep_dev_cells_slots  = n_slots;
    g_substep_dev_dyn_cap      = dyn_cap;
    g_substep_dev_out_rows     = out_rows;
    g_substep_dev_cells_packed = 0;
    g_substep_dirty_prefix_max = 0;
    g_substep_prepacked_act_rows = 0;
    g_substep_ghost_sync_all   = 0;
    g_substep_allow_later_full_pack = want_later_compact ? 1 : 0;
    g_substep_has_later_rows   = (n_rows_later > 0) ? 1 : 0;
    g_substep_dev_cells_active = 1;

#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    g_substep_first_sparse_only = first_sparse_only;
    if(want_first_compact) {
        if(g_substep_dev_geom_cells != nullptr && g_substep_dev_geom_cap < n_slots) {
            gizmo_gpu_free_device_unfenced(g_substep_dev_geom_cells);
            g_substep_dev_geom_cells = nullptr;
            g_substep_dev_geom_cap = 0;
        }
        const bool reuse_geom = (g_substep_dev_geom_cells != nullptr && g_substep_dev_geom_cap >= n_slots);
        int geom_alloc_cap = n_slots;
        if(!reuse_geom) {
            const int padded = (n_slots <= INT_MAX - (n_slots >> 4) - 256) ? (n_slots + (n_slots >> 4) + 256) : n_slots;
            const size_t cur_cells_b = (size_t)g_substep_dev_cells_cap * sizeof(struct transport_substep_cell_compact)
                                     + (size_t)g_substep_dev_dyn_alloc_cap * sizeof(struct transport_substep_cell_dyn)
                                     + (size_t)g_substep_dev_out_alloc_cap * sizeof(struct transport_substep_out);
            const size_t padded_b = (size_t)padded * sizeof(struct transport_substep_cell_geom);
            /* CSR, compact cells, dyn staging, outputs, and prior caches are already allocated and
             * reflected in current free HBM, so check only the incremental geometry allocation. */
            if(cur_cells_b + padded_b <= GIZMO_SUBSTEP_DEV_POOL_CAP_BYTES
               && gizmo_device_has_room(padded_b, 0.5)) {
                geom_alloc_cap = padded;
            }
        }
        const size_t geom_bytes = (size_t)geom_alloc_cap * sizeof(struct transport_substep_cell_geom);
        const size_t geom_need_b = reuse_geom ? 0 : geom_bytes;
        if(reuse_geom || gizmo_device_has_room(geom_need_b, 0.5)) {
            if(!reuse_geom) {
                g_substep_dev_geom_cells = (struct transport_substep_cell_geom *)
                    gizmo_gpu_alloc_device(geom_bytes, "tsub_dev_geom_cells");
                if(g_substep_dev_geom_cells) {
                    g_substep_dev_geom_cap = geom_alloc_cap;
                } else if(geom_alloc_cap > n_slots) {
                    const size_t exact_b = (size_t)n_slots * sizeof(struct transport_substep_cell_geom);
                    g_substep_dev_geom_cells = (struct transport_substep_cell_geom *)
                        gizmo_gpu_alloc_device(exact_b, "tsub_dev_geom_cells");
                    if(g_substep_dev_geom_cells) {g_substep_dev_geom_cap = n_slots;}
                }
            }
            if(g_substep_dev_geom_cells) {
                g_substep_first_geom_active = 1;
            }
        }
    }
    if(want_first_compact && first_sparse_only && !g_substep_first_geom_active) {
        hydro_substep_cells_release(false, /*free_dev_pool=*/true);
        return;
    }
#else
    (void)first_sparse_only;
#endif
#else
    (void)n_slots; (void)num_ghosts; (void)total_later_rows;
#endif
}

int hydro_substep_dev_cache_can_run_first_compact(int n_rows_now, int64_t n_pairs_now)
{
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    if(gizmo_gpu_default_space_is_host() == 0
       && g_substep_dev_csr_active && g_substep_dev_cells_active
       && g_substep_first_geom_active && !g_substep_dev_cells_packed
       && n_rows_now > 0 && n_rows_now <= g_substep_dev_csr_rows
       && n_pairs_now <= g_substep_dev_csr_pairs
       && n_rows_now <= g_substep_dev_out_rows) {
        return 1;
    }
#else
    (void)n_rows_now; (void)n_pairs_now;
#endif
    return 0;
}

int hydro_substep_dev_cache_can_pack_first_device_only(int n_rows_now, int n_gas, int num_local, int num_ghosts)
{
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    if(gizmo_gpu_default_space_is_host() == 0
       && gizmo_particle_storage_is_device_resident() != 0
       && g_substep_dev_csr_active && g_substep_dev_cells_active
       && g_substep_first_geom_active && !g_substep_dev_cells_packed
       && n_rows_now > 0 && n_rows_now == g_substep_dev_csr_rows
       && n_gas <= g_substep_dev_cells_slots
       && (num_local + num_ghosts) <= g_substep_dev_cells_slots
       && transport_substep_device_active() != nullptr
       && transport_substep_device_offsets() != nullptr) {
        return 1;
    }
#else
    (void)n_rows_now; (void)n_gas; (void)num_local; (void)num_ghosts;
#endif
    return 0;
}

#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
struct TransportTouchedCount {
    int slots = 0;
    int ghosts = 0;

    KOKKOS_INLINE_FUNCTION TransportTouchedCount &operator+=(const TransportTouchedCount &other)
    {
        slots += other.slots;
        ghosts += other.ghosts;
        return *this;
    }
};

/* Materialize the device-resident touched-ghost list on host ONLY when a host-fallback
 * ghost unpack/sync path actually requests it. Returns true if g_substep_touched_ghosts
 * is ready (or no filtering is active), false on failure (caller fails closed to sync_all). */
static bool hydro_substep_materialize_touched_ghosts_host(void)
{
    if(!g_substep_touch_active || !g_substep_touched_ghosts_dev_pending) {return true;}
    const int n_gh = g_substep_touched_ghosts_dev_count;
    if(!g_substep_first_summary_d || n_gh <= 0 || n_gh + 2 > g_substep_first_summary_cap) {
        hydro_substep_invalidate_pending_touched_ghosts(/*force_sync_all=*/true);
        return false;
    }
    try {
        g_substep_touched_ghosts.resize((size_t)n_gh);
        using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        Kokkos::deep_copy(
            Kokkos::View<int *, Kokkos::HostSpace, Unmanaged>(g_substep_touched_ghosts.data(), (size_t)n_gh),
            Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged>(g_substep_first_summary_d + 2, (size_t)n_gh));
        std::sort(g_substep_touched_ghosts.begin(), g_substep_touched_ghosts.end());
        g_substep_touched_ghosts_dev_pending = 0;
        g_substep_touched_ghosts_dev_count = 0;
        return true;
    } catch(...) {
        g_substep_touched_ghosts.clear();
        hydro_substep_invalidate_pending_touched_ghosts(/*force_sync_all=*/true);
        return false;
    }
}

/* The compact pack only needs the union of query and supply slots. Keep
 * the hash and touched-ghost list on device; export only the 2-int summary
 * metadata via pinned host memory and materialize ghost IDs lazily if a host
 * ghost filter ever runs. Neither the CSR nor packed cell data crosses back. */
static bool hydro_substep_pack_first_resident(int rows, int64_t pairs, int n_gas, int ghost_base, int ghosts,
                                              uint64_t active_bins, bool prepare_kick, bool zero_ghost_wakeups,
                                              int &any_inactive)
{
    hydro_substep_invalidate_pending_touched_ghosts(/*force_sync_all=*/false);
    if(!transport_substep_device_offsets() || !transport_substep_device_active()
       || (pairs > 0 && !transport_substep_device_neighbors())) {return false;}

    constexpr int max_hash = 1 << 21;
    constexpr int max_summary_ints = (1 << 20) / sizeof(int);
    const int ghost_limit = std::min(ghosts, max_summary_ints - 2);
    const int gas_slots = n_gas + ghosts;
    const int64_t max_touched = std::min<int64_t>(gas_slots / 2, rows + pairs);
    int cap = 64;
    while(cap < max_hash && cap < 2 * max_touched) {cap *= 2;}
    const int need_hash_ints = cap + 1;
    const int need_sum_ints = ghost_limit + 2;

    /* Acquire RAII scratch lease BEFORE any headroom check, allocation, or pointer capture so
     * re-entrant OOM trim inside gizmo_gpu_alloc_* can never free a borrowed scratch buffer. */
    struct FirstScratchLease {
        int &flag;
        explicit FirstScratchLease(int &f) : flag(f) {flag = 1;}
        ~FirstScratchLease() {flag = 0;}
    } scratch_lease(g_substep_first_scratch_in_use);

    const bool need_hash_grow = (!g_substep_first_hash_d || g_substep_first_hash_cap < need_hash_ints);
    const bool need_sum_grow  = (!g_substep_first_summary_d || g_substep_first_summary_cap < need_sum_ints);
    const bool need_meta_pin  = (!g_substep_first_meta_pin);
    const int alloc_hash_ints = need_hash_grow
        ? std::min(max_hash + 1, std::max(need_hash_ints, 4097))
        : g_substep_first_hash_cap;
    const int alloc_sum_ints = need_sum_grow
        ? std::min(max_summary_ints, std::max(need_sum_ints + (need_sum_ints >> 2), 258))
        : g_substep_first_summary_cap;

    const size_t add_dev_bytes = (need_hash_grow ? (size_t)alloc_hash_ints * sizeof(int) : 0u)
                               + (need_sum_grow  ? (size_t)alloc_sum_ints  * sizeof(int) : 0u);
    if(add_dev_bytes > 0 && !gizmo_device_has_room(add_dev_bytes, 0.5)) {return false;}

    if(need_hash_grow || need_sum_grow || need_meta_pin) {
        /* Previous calls always complete the blocking parallel_reduce (or recovery fence) before
         * releasing the scratch lease, so retained scratch buffers have no kernels in flight. */
        struct ScopedDevInt {
            int *p = nullptr;
            ~ScopedDevInt() {if(p) {gizmo_gpu_free_device_unfenced(p);}}
        } new_hash, new_sum;
        struct ScopedPinInt {
            int *p = nullptr;
            ~ScopedPinInt() {if(p) {gizmo_gpu_free_pinned_host(p);}}
        } new_meta;
        if(need_hash_grow) {
            new_hash.p = (int *)gizmo_gpu_alloc_device((size_t)alloc_hash_ints * sizeof(int), "tsub_first_slot_hash");
            if(!new_hash.p) {return false;}
        }
        if(need_sum_grow) {
            new_sum.p = (int *)gizmo_gpu_alloc_device((size_t)alloc_sum_ints * sizeof(int), "tsub_first_touched_ghosts_d");
            if(!new_sum.p) {return false;}
        }
        if(need_meta_pin) {
            new_meta.p = (int *)gizmo_gpu_alloc_pinned_host(2 * sizeof(int), "tsub_first_meta_pin");
            if(!new_meta.p) {return false;}
        }
        if(new_hash.p) {
            if(g_substep_first_hash_d) {gizmo_gpu_free_device_unfenced(g_substep_first_hash_d);}
            g_substep_first_hash_d = new_hash.p; new_hash.p = nullptr;
            g_substep_first_hash_cap = alloc_hash_ints;
        }
        if(new_sum.p) {
            if(g_substep_first_summary_d) {gizmo_gpu_free_device_unfenced(g_substep_first_summary_d);}
            g_substep_first_summary_d = new_sum.p; new_sum.p = nullptr;
            g_substep_first_summary_cap = alloc_sum_ints;
        }
        if(new_meta.p) {
            g_substep_first_meta_pin = new_meta.p; new_meta.p = nullptr;
        }
    }

    /* Capture all graph & scratch pointers AFTER allocations so any re-entrant OOM trim cannot
     * invalidate a previously captured pointer. */
    const int64_t *offsets = transport_substep_device_offsets();
    const int *active = transport_substep_device_active();
    const int *neighbors = transport_substep_device_neighbors();
    const int64_t *starts = g_substep_dev_pair_starts;
    if(!offsets || !active || (pairs > 0 && !neighbors)) {return false;}
    int *const hash = g_substep_first_hash_d;
    int *const summary = g_substep_first_summary_d;
    int *const meta_pin = g_substep_first_meta_pin;

    int packed = 0;
    bool ok = false;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        const Kokkos::DefaultExecutionSpace exec;
        using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        /* O(N_active) clear: touch ONLY the current call's logical extent (cap + 1), never the
         * retained high-water pool capacity. */
        Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged>(hash, (size_t)need_hash_ints), -1);
        const uint32_t mask = (uint32_t)(cap - 1);
        const int probes = std::min(cap, 256);
        const int ghost_end = ghost_base + ghosts;
        auto claim = KOKKOS_LAMBDA(int s) {
            if(s < 0 || s >= ghost_end || (s >= n_gas && s < ghost_base)) {return;}
            uint32_t h = (uint32_t(s) * 2654435761u) & mask;
            for(int k = 0; k < probes; k++, h = (h + 1u) & mask) {
                int prev = Kokkos::atomic_load(hash + h);
                if(prev == -1) {prev = Kokkos::atomic_compare_exchange(hash + h, -1, s);}
                if(prev == -1 || prev == s) {return;}
            }
            Kokkos::atomic_store(hash + cap, 0);
        };
        Kokkos::parallel_for("tsub_first_claim_slots", Kokkos::RangePolicy<>(exec, 0, rows),
            KOKKOS_LAMBDA(int a) {
                claim(active[a]);
                const int64_t start = starts ? starts[a] : offsets[a];
                const int64_t end = start + offsets[a + 1] - offsets[a];
                for(int64_t q = start; q < end; q++) {claim(neighbors[q]);}
            });
        /* Count all touched slots and export the ghost subset from the same scan.
         * Enqueue the 8-byte summary metadata D2H before the blocking parallel_reduce
         * on the same stream so meta_pin[0..1] are host-visible with zero extra fences. */
        Kokkos::parallel_scan("tsub_first_touched_counts", Kokkos::RangePolicy<>(exec, 0, cap + 1),
            KOKKOS_LAMBDA(int q, TransportTouchedCount &count, bool final) {
                if(q == cap) {
                    if(final) {
                        summary[0] = hash[cap] == -1 && count.slots < gas_slots / 2
                            && count.ghosts <= ghost_limit ? count.slots : 0;
                        summary[1] = count.ghosts;
                    }
                } else {
                    const int s = hash[q];
                    if(s < 0) {return;}
                    count.slots++;
                    if(s >= ghost_base) {
                        if(final && count.ghosts < ghost_limit) {summary[2 + count.ghosts] = s;}
                        count.ghosts++;
                    }
                }
            });
        Kokkos::deep_copy(exec,
            Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unmanaged>(meta_pin, 2),
            Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged>(summary, 2));
        particle_data *p = P;
        const gas_cell_data *c = CellP;
        auto *cells = g_substep_dev_cells;
        auto *geom = g_substep_dev_geom_cells;
        const int kick_rows = prepare_kick ? rows : 0;
        const int num_part = NumPart;
        const int cell_slots = g_substep_dev_cells_slots;
        const int wakeup_rows = zero_ghost_wakeups ? ghosts : 0;
        const int work = std::max(cap, std::max(kick_rows, wakeup_rows));
        Kokkos::parallel_reduce("tsub_first_pack_resident", Kokkos::RangePolicy<>(exec, 0, work),
            KOKKOS_LAMBDA(int q, int &flags) {
                if(!summary[0]) {return;}
                if(q < wakeup_rows) {p[ghost_base + q].wakeup = 0;}
                if(q < kick_rows) {
                    flags |= transport_kick_row_flag(active[q], p, c, num_part, n_gas, cell_slots) << 1;
                }
                if(q >= cap) {return;}
                const int s = hash[q];
                if(s < 0) {return;}
                pack_substep_cell_full(cells[s], s, p, c);
                pack_substep_cell_geom(geom[s], s, p, c);
                if(p[s].Type == 0 && p[s].Mass > 0) {
                    const int bin = p[s].TimeBin;
                    if(bin < 0 || bin >= TIMEBINS || !(active_bins & (1ULL << bin))) {flags |= 1;}
                }
            }, Kokkos::BOr<int>(packed));
        if(!gizmo_gpu_check_last_error("tsub_first_pack_resident", rows) && meta_pin[0] > 0) {
            const int n_gh = (meta_pin[1] > 0 && meta_pin[1] <= ghost_limit) ? meta_pin[1] : 0;
            g_substep_touched_ghosts.clear();
            g_substep_touched_ghosts_dev_count = n_gh;
            g_substep_touched_ghosts_dev_pending = (n_gh > 0) ? 1 : 0;
            g_substep_touch_active = 1;
            any_inactive = packed & 1;
            g_substep_first_kick_rows = kick_rows;
            g_substep_first_kick_flags = packed >> 1;
            ok = true;
        }
    } catch(const std::bad_alloc &) {
        hydro_substep_release_fence_checked(g_substep_release_recover_lbl, "tsub_first_pack_resident");
    } catch(...) {
        hydro_substep_release_fence_checked(g_substep_release_recover_lbl, "tsub_first_pack_resident");
        gizmo_request_controlled_stop(90009001, "Resident transport cell pack failed", __FILE__, __LINE__, __FUNCTION__);
    }
    return ok;
}

static void hydro_substep_scatter_first_chunk(const Kokkos::DefaultExecutionSpace &exec,
                                              struct transport_substep_cell_compact *cells,
                                              struct transport_substep_cell_geom *gcells,
                                              const int *d_slots,
                                              const struct transport_substep_cell_compact *d_full,
                                              const struct transport_substep_cell_geom *d_geom,
                                              int cnt, int max_slots)
{
    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace> pol(exec, 0, cnt);
    Kokkos::parallel_for("hydro_substep_scatter_first", pol, KOKKOS_LAMBDA(int q) {
        const int s = d_slots[q];
        if(s >= 0 && s < max_slots) {
            cells[s]  = d_full[q];
            gcells[s] = d_geom[q];
        }
    });
}
#endif

#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
int hydro_substep_dev_cache_first_kick_flags(int rows)
{
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    if(rows > 0 && rows == g_substep_first_kick_rows && g_substep_dev_cells_packed) {
        return g_substep_first_kick_flags;
    }
#else
    (void)rows;
#endif
    return -1;
}
#endif

int hydro_substep_dev_cache_pack_first(struct particle_data *P_host,
                                       struct gas_cell_data *CellP_host,
                                       int n_gas, int num_local, int num_ghosts,
                                       const int *active_host, int n_rows_all,
                                       const int64_t *offsets_host, const int *neighbors_host,
                                       bool prepare_kick, bool zero_ghost_wakeups, bool &ghost_wakeups_zeroed)
{
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    g_substep_first_kick_rows = 0;
    if(!g_substep_dev_cells_active || !g_substep_first_geom_active || g_substep_dev_cells_packed) {return 0;}
    if(n_gas > g_substep_dev_cells_slots || (num_local + num_ghosts) > g_substep_dev_cells_slots) {
        hydro_substep_cells_release();
        return 0;
    }
    hydro_substep_invalidate_pending_touched_ghosts(/*force_sync_all=*/false);
    g_substep_touch_active = 0;
    g_substep_touch_ht.clear();
    g_substep_touch_ht_mask = 0u;
    g_substep_touch_ht_probe = 0u;
    const int n_slots = g_substep_dev_cells_slots;
    const int n_gas_tot = n_gas + ((num_ghosts > 0) ? num_ghosts : 0);
    int any_inactive = 0;
    int used_sparse = 0;
    static_assert(TIMEBINS <= 64, "TimeBinActive bitmask requires TIMEBINS <= 64");
    uint64_t tb_active_mask = 0ULL;
    for(int b = 0; b < TIMEBINS; b++) {
        if(TimeBinActive[b]) {tb_active_mask |= (1ULL << b);}
    }
    const bool in_place_gpu = (gizmo_particle_storage_is_device_resident() != 0
                               && P_host == P && CellP_host == CellP);

    const bool sparse = hydro_substep_first_sparse_eligible(n_rows_all, n_gas_tot);
    if(sparse && in_place_gpu && n_rows_all <= g_substep_dev_csr_rows
       && (n_rows_all == g_substep_dev_csr_rows || offsets_host != nullptr)) {
        const int64_t pairs = n_rows_all == g_substep_dev_csr_rows
            ? g_substep_dev_csr_pairs : offsets_host[n_rows_all];
        used_sparse = hydro_substep_pack_first_resident(n_rows_all, pairs, n_gas, num_local, num_ghosts,
                                                       tb_active_mask, prepare_kick, zero_ghost_wakeups, any_inactive);
        if(used_sparse) {ghost_wakeups_zeroed = zero_ghost_wakeups;}
        if(gizmo_controlled_stop_local_reason()) {return 0;}
    }

    /* Sparse touched-slot fast path for medium steps (n_rows_all < n_gas_tot / 4):
     * Deduplicate unique slots in {active[0..n_rows_all)} U {neighbors[0..csr_pairs)} in
     * strictly O(n_rows_all + n_pairs_all) time and memory using a bounded lock-free open-addressing
     * hash set (<= 16 MiB, zero n_slots allocation or scan), collecting both touched_slots and
     * touched_ghosts (reused by later ghost delta syncs). */
    if(!used_sparse && sparse
       && !neighbors_host && gizmo_sym_ensure_host_csr()) {
        neighbors_host = gizmo_sym_neighbor_list.neighbors;
    }
    if(!used_sparse && sparse
       && active_host != nullptr && offsets_host != nullptr && neighbors_host != nullptr
       && n_slots > 0) {
        const int64_t n_pairs_all = offsets_host[n_rows_all];
        const uint64_t n_raw = (uint64_t)n_rows_all + (uint64_t)((n_pairs_all > 0) ? n_pairs_all : 0);
        const uint64_t max_u_lim = (uint64_t)(n_gas_tot / 2);
        const uint64_t target_u = (n_raw < max_u_lim) ? n_raw : max_u_lim;
        static constexpr uint32_t MAX_TOUCH_HT_SLOTS = (1u << 22); /* 4M ints = 16 MiB cap */
        uint32_t hash_cap = 64u;
        while(hash_cap < MAX_TOUCH_HT_SLOTS && (uint64_t)hash_cap < target_u * 2ULL) {
            hash_cap <<= 1;
        }
        const uint32_t hash_mask = hash_cap - 1u;
        const uint32_t probe_lim = (hash_cap < 256u) ? hash_cap : 256u;
        bool stamp_ok = true;
        try {
            g_substep_touch_ht.resize((size_t)hash_cap);
        } catch(const std::bad_alloc &) {
            std::vector<int>().swap(g_substep_touch_ht);
            stamp_ok = false;
        }
        if(stamp_ok) {
            int *ht = g_substep_touch_ht.data();
            const int init_thr = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)hash_cap);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(init_thr)
#endif
            for(uint32_t h = 0; h < hash_cap; h++) {ht[h] = -1;}
            const int stamp_thr = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows_all);
            int nthreads = 1;
#ifdef _OPENMP
            if(stamp_thr) {nthreads = omp_get_max_threads();}
#endif
            if(nthreads < 1) {nthreads = 1;}
            bool vec_ok = true;
            std::vector<std::vector<int>> tls_slots;
            std::vector<std::vector<int>> tls_ghosts;
            try {
                tls_slots.resize((size_t)nthreads);
                tls_ghosts.resize((size_t)nthreads);
            } catch(const std::bad_alloc &) {vec_ok = false;}
            if(vec_ok) {
                int any_oom = 0, ht_overflow = 0;
                const int ghost_hi = num_local + ((num_ghosts > 0) ? num_ghosts : 0);
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) reduction(|:any_oom, ht_overflow) if(stamp_thr && nthreads > 1)
#endif
                {
                    int tid = 0, nt = 1;
#ifdef _OPENMP
                    tid = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
                    const int slot_id = (tid < nthreads) ? tid : 0;
                    std::vector<int> &my_slots = tls_slots[(size_t)slot_id];
                    std::vector<int> &my_ghosts = tls_ghosts[(size_t)slot_id];
                    auto claim_slot = [&](int s) {
                        if(s < 0 || s >= n_slots) {return;}
                        if(s >= n_gas && (s < num_local || s >= ghost_hi)) {return;}
                        uint32_t idx = gizmo_hash_slot_u32(s) & hash_mask;
                        for(uint32_t probe = 0; probe < probe_lim; probe++) {
                            const int cur = (nt > 1) ? Kokkos::atomic_load(&ht[idx]) : ht[idx];
                            if(cur == s) {return;}
                            if(cur == -1) {
                                const int prev = (nt > 1)
                                    ? Kokkos::atomic_compare_exchange(&ht[idx], -1, s)
                                    : (ht[idx] = s, -1);
                                if(prev == -1) {
                                    my_slots.push_back(s);
                                    if(s >= num_local && s < ghost_hi) {my_ghosts.push_back(s);}
                                    return;
                                }
                                if(prev == s) {return;}
                            }
                            idx = (idx + 1u) & hash_mask;
                        }
                        ht_overflow = 1; /* probe limit reached -> fall back to sort+unique dedup */
                    };
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
                    for(int aa = 0; aa < n_rows_all; aa++) {
                        if(any_oom || ht_overflow) {continue;}
                        try {
                            claim_slot(active_host[aa]);
                            const int64_t q0 = offsets_host[aa], q1 = offsets_host[aa + 1];
                            for(int64_t q = q0; q < q1 && !ht_overflow; q++) {claim_slot(neighbors_host[q]);}
                        } catch(const std::bad_alloc &) {any_oom = 1;}
                    }
                }
                int n_touched = 0, n_touched_gh = 0, used_sort_dedup = 0;
                if(!any_oom && !ht_overflow) {
                    for(int t = 0; t < nthreads; t++) {
                        n_touched    += (int)tls_slots[(size_t)t].size();
                        n_touched_gh += (int)tls_ghosts[(size_t)t].size();
                    }
                } else if(!any_oom && ht_overflow) {
                    /* Already-claimed slots are all distinct, so their sum lower-bounds n_touched;
                     * only run the bounded sort+unique fallback when the CSR can still be sparse. */
                    int64_t n_claimed = 0;
                    for(int t = 0; t < nthreads; t++) {n_claimed += (int64_t)tls_slots[(size_t)t].size();}
                    static constexpr uint64_t MAX_SORT_RAW = 16ULL * 1024ULL * 1024ULL;
                    std::vector<std::vector<int>>().swap(tls_slots);
                    std::vector<std::vector<int>>().swap(tls_ghosts);
                    std::vector<int>().swap(g_substep_touch_ht);
                    if(n_claimed < (int64_t)(n_gas_tot / 2) && n_raw <= MAX_SORT_RAW) {
                        try {
                            std::vector<int> all_raw;
                            all_raw.reserve((size_t)n_raw);
                            auto push_valid = [&](int s) {
                                if(s >= 0 && s < n_slots && (s < n_gas || (s >= num_local && s < ghost_hi))) {
                                    all_raw.push_back(s);
                                }
                            };
                            for(int aa = 0; aa < n_rows_all; aa++) {
                                push_valid(active_host[aa]);
                                const int64_t q0 = offsets_host[aa], q1 = offsets_host[aa + 1];
                                for(int64_t q = q0; q < q1; q++) {push_valid(neighbors_host[q]);}
                            }
                            std::sort(all_raw.begin(), all_raw.end());
                            all_raw.erase(std::unique(all_raw.begin(), all_raw.end()), all_raw.end());
                            n_touched = (int)all_raw.size();
                            if(n_touched > 0 && n_touched < n_gas_tot / 2) {
                                g_substep_touched_slots.swap(all_raw);
                                g_substep_touched_ghosts.clear();
                                for(int s : g_substep_touched_slots) {
                                    if(s >= num_local && s < ghost_hi) {g_substep_touched_ghosts.push_back(s);}
                                }
                                n_touched_gh = (int)g_substep_touched_ghosts.size();
                                used_sort_dedup = 1;
                            }
                        } catch(const std::bad_alloc &) {any_oom = 1;}
                    }
                }
                void *pin_slots[2] = {NULL, NULL};
                size_t pin_slot_bytes = 0;
                const size_t full_sz = sizeof(struct transport_substep_cell_compact);
                const size_t geom_sz = sizeof(struct transport_substep_cell_geom);
                const size_t trip_sz = sizeof(int) + full_sz + geom_sz;
                const bool have_staged_sparse = (gizmo_gpu_copy_staging_get_slots(&pin_slots[0], &pin_slots[1], &pin_slot_bytes)
                    && pin_slot_bytes >= trip_sz + 192);
                if(!any_oom && n_touched > 0 && n_touched < n_gas_tot / 2
                   && (in_place_gpu || have_staged_sparse)) {
                    bool slots_ok = true;
                    if(!used_sort_dedup) {
                        try {
                            g_substep_touched_slots.resize((size_t)n_touched);
                            g_substep_touched_ghosts.resize((size_t)n_touched_gh);
                        } catch(const std::bad_alloc &) {slots_ok = false;}
                        if(slots_ok) {
                            int *tbuf = g_substep_touched_slots.data();
                            int *tgh  = g_substep_touched_ghosts.data();
                            int pos = 0, gpos = 0;
                            for(int t = 0; t < nthreads; t++) {
                                if(!tls_slots[(size_t)t].empty()) {
                                    memcpy(tbuf + pos, tls_slots[(size_t)t].data(), tls_slots[(size_t)t].size() * sizeof(int));
                                    pos += (int)tls_slots[(size_t)t].size();
                                }
                                if(!tls_ghosts[(size_t)t].empty()) {
                                    memcpy(tgh + gpos, tls_ghosts[(size_t)t].data(), tls_ghosts[(size_t)t].size() * sizeof(int));
                                    gpos += (int)tls_ghosts[(size_t)t].size();
                                }
                            }
                        }
                    }
                    if(slots_ok && in_place_gpu) {
                        /* Zero host-IF round-trip: upload only the int slot list (4 B/slot) and pack
                         * directly from HBM-resident P/CellP into g_substep_dev_cells + geom_cells. */
                        const size_t tslot_b = (size_t)n_touched * sizeof(int);
                        if(gizmo_device_has_room(tslot_b, 0.5)) {
                            int *d_tslots = (int *) gizmo_gpu_alloc_device(tslot_b, "tsub_pack_sp_idx");
                            if(d_tslots) {
                                Kokkos::DefaultExecutionSpace exec;
                                int sp_err = 0;
                                int sp_inact = 0;
                                if(!gizmo_gpu_copy_to_device_staged(d_tslots, g_substep_touched_slots.data(), tslot_b)) {
                                    sp_err = 1;
                                } else {
                                    try {
                                        GIZMO_GPU_ENSURE_ALL_FRESH();
                                        struct particle_data *P_d = P_host;
                                        const struct gas_cell_data *CellP_d = CellP_host;
                                        struct transport_substep_cell_compact *cells = g_substep_dev_cells;
                                        struct transport_substep_cell_geom *gcells = g_substep_dev_geom_cells;
                                        const int *d_idx = d_tslots;
                                        const int max_s = n_slots;
                                        const uint64_t tb_mask = tb_active_mask;
                                        Kokkos::parallel_reduce("hydro_substep_pack_first_sp_inplace",
                                            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_touched),
                                            KOKKOS_LAMBDA(const int q, int &l_inact) {
                                                const int s = d_idx[q];
                                                if(s < 0 || s >= max_s) {return;}
                                                pack_substep_cell_full(cells[s], s, P_d, CellP_d);
                                                pack_substep_cell_geom(gcells[s], s, P_d, CellP_d);
                                                if(P_d[s].Type == 0 && P_d[s].Mass > 0) {
                                                    const int tb = (int)P_d[s].TimeBin;
                                                    if(tb < 0 || tb >= TIMEBINS || !(((tb_mask >> tb) & 1ULL) != 0ULL)) {
                                                        l_inact |= 1;
                                                    }
                                                }
                                            }, Kokkos::BOr<int>(sp_inact));
                                        if(gizmo_gpu_check_last_error("hydro_substep_pack_first_sp_inplace", n_touched, 0)) {
                                            sp_err = 1;
                                        }
                                    } catch(const std::exception &) {
                                        sp_err = 1;
                                    }
                                }
                                if(sp_err) {
                                    try { exec.fence(g_substep_release_recover_lbl); }
                                    catch(const std::exception &e) {
                                        char fmsg[256];
                                        snprintf(fmsg, sizeof(fmsg), "hydro_substep_dev_cache_pack_first: sparse in-place recovery fence failed: %s", e.what());
                                        gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
                                    } catch(...) {
                                        gizmo_fatal_hard_exit_reviewed(90009003, "hydro_substep_dev_cache_pack_first: sparse in-place recovery fence failed",
                                                                       __FILE__, __LINE__, __FUNCTION__);
                                    }
                                    gizmo_gpu_free_device_unfenced(d_tslots);
                                    gizmo_request_controlled_stop(90009001, "hydro_substep_dev_cache_pack_first: sparse in-place pack failed",
                                                                  __FILE__, __LINE__, __FUNCTION__);
                                    hydro_substep_first_geom_release(false, true, /*free_dev_geom=*/true);
                                    hydro_substep_cells_release(true, /*free_dev_pool=*/true);
                                    return 0;
                                }
                                gizmo_gpu_free_device_unfenced(d_tslots);
                                any_inactive |= sp_inact;
                                if(!used_sort_dedup) {
                                    g_substep_touch_ht_mask = hash_mask;
                                    g_substep_touch_ht_probe = probe_lim;
                                } else {
                                    g_substep_touch_ht.clear();
                                    g_substep_touch_ht_mask = 0u;
                                    g_substep_touch_ht_probe = 0u;
                                }
                                g_substep_touch_active = 1;
                                used_sparse = 1;
                            }
                        }
                    }
                    if(slots_ok && !used_sparse && have_staged_sparse) {
                        int *tslots = g_substep_touched_slots.data();

                        size_t chunk_cap_bytes = (pin_slot_bytes > 192) ? (pin_slot_bytes - 192) : 0;
                        if(chunk_cap_bytes > 8ULL * 1024ULL * 1024ULL) {chunk_cap_bytes = 8ULL * 1024ULL * 1024ULL;}
                        int chunk_max = (int)(chunk_cap_bytes / trip_sz);
                        if(chunk_max > n_touched) {chunk_max = n_touched;}
                        if(chunk_max > 0) {
                            const size_t d_slot_b = ((size_t)chunk_max * sizeof(int) + 63u) & ~(size_t)63u;
                            const size_t d_full_b = ((size_t)chunk_max * full_sz + 63u) & ~(size_t)63u;
                            const size_t d_geom_b = ((size_t)chunk_max * geom_sz + 63u) & ~(size_t)63u;
                            const size_t d_one_b  = d_slot_b + d_full_b + d_geom_b;
                            if(gizmo_device_has_room(2 * d_one_b, 0.5)) {
                                char *d_chunk[2] = {nullptr, nullptr};
                                d_chunk[0] = (char *) gizmo_gpu_alloc_device(d_one_b, "tsub_pack_sp_0");
                                d_chunk[1] = (char *) gizmo_gpu_alloc_device(d_one_b, "tsub_pack_sp_1");
                                if(d_chunk[0] && d_chunk[1]) {
                                    Kokkos::DefaultExecutionSpace exec;
                                    GizmoGpuEvent ev[2];
                                    const int have_ev = (ev[0].create() == 0 && ev[1].create() == 0) ? 1 : 0;
                                    if(!have_ev) {ev[0].destroy(); ev[1].destroy();}
                                    int slot = 0, in_flight[2] = {0, 0}, ev_ok[2] = {0, 0}, sync_err = 0;
                                    for(int off = 0; off < n_touched && !sync_err; off += chunk_max) {
                                        const int cnt = (n_touched - off < chunk_max) ? (n_touched - off) : chunk_max;
                                        if(in_flight[slot]) {
                                            if(ev_ok[slot]) {
                                                if(ev[slot].synchronize() != 0) {sync_err = 1; break;}
                                            } else {
                                                try { exec.fence("tsub_pack_sp_chunk"); }
                                                catch(const std::exception &) { sync_err = 1; break; }
                                            }
                                            in_flight[slot] = 0; ev_ok[slot] = 0;
                                        }
                                        char *hb = (char *) pin_slots[slot];
                                        const size_t h_slot_b = ((size_t)cnt * sizeof(int) + 63u) & ~(size_t)63u;
                                        const size_t h_full_b = ((size_t)cnt * full_sz + 63u) & ~(size_t)63u;
                                        int *h_slots = (int *) hb;
                                        struct transport_substep_cell_compact *h_full = (struct transport_substep_cell_compact *)(hb + h_slot_b);
                                        struct transport_substep_cell_geom *h_geom = (struct transport_substep_cell_geom *)(hb + h_slot_b + h_full_b);
                                        int chunk_inact = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:chunk_inact) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, cnt))
#endif
                                        for(int q = 0; q < cnt; q++) {
                                            const int idx = tslots[off + q];
                                            h_slots[q] = idx;
                                            pack_substep_cell_full(h_full[q], idx, P_host, CellP_host);
                                            pack_substep_cell_geom(h_geom[q], idx, P_host, CellP_host);
                                            if(P_host[idx].Type == 0 && P_host[idx].Mass > 0 && !TimeBinActive[P_host[idx].TimeBin]) {
                                                chunk_inact |= 1;
                                            }
                                        }
                                        any_inactive |= chunk_inact;

                                        int *d_slots = (int *) d_chunk[slot];
                                        struct transport_substep_cell_compact *d_full = (struct transport_substep_cell_compact *)(d_chunk[slot] + d_slot_b);
                                        struct transport_substep_cell_geom *d_geom = (struct transport_substep_cell_geom *)(d_chunk[slot] + d_slot_b + d_full_b);
                                        try {
                                            Kokkos::deep_copy(exec,
                                                Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_slots, (size_t)cnt),
                                                Kokkos::View<const int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_slots, (size_t)cnt));
                                            Kokkos::deep_copy(exec,
                                                Kokkos::View<struct transport_substep_cell_compact*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_full, (size_t)cnt),
                                                Kokkos::View<const struct transport_substep_cell_compact*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_full, (size_t)cnt));
                                            Kokkos::deep_copy(exec,
                                                Kokkos::View<struct transport_substep_cell_geom*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_geom, (size_t)cnt),
                                                Kokkos::View<const struct transport_substep_cell_geom*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_geom, (size_t)cnt));
                                            hydro_substep_scatter_first_chunk(exec, g_substep_dev_cells, g_substep_dev_geom_cells,
                                                                              d_slots, d_full, d_geom, cnt, n_slots);
                                        } catch(const std::exception &) {
                                            sync_err = 1;
                                            break;
                                        }
                                        /* Record reuse event AFTER scatter so neither pin_slots nor d_chunk is overwritten in flight. */
                                        ev_ok[slot] = (have_ev && ev[slot].record(exec) == 0) ? 1 : 0;
                                        if(!ev_ok[slot]) {
                                            try { exec.fence("tsub_pack_sp_rec_fb"); }
                                            catch(const std::exception &) { sync_err = 1; break; }
                                        }
                                        in_flight[slot] = ev_ok[slot];
                                        slot ^= 1;
                                    }
                                    if(have_ev) {
                                        for(int s = 0; s < 2; s++) {
                                            if(!sync_err && in_flight[s] && ev_ok[s] && ev[s].synchronize() != 0) {sync_err = 1;}
                                        }
                                        ev[0].destroy(); ev[1].destroy();
                                    } else if(!sync_err && (in_flight[0] || in_flight[1])) {
                                        try { exec.fence("tsub_pack_sp_done"); }
                                        catch(const std::exception &) { sync_err = 1; }
                                    }
                                    if(sync_err) {
                                        try { exec.fence(g_substep_release_recover_lbl); }
                                        catch(const std::exception &e) {
                                            char fmsg[256];
                                            snprintf(fmsg, sizeof(fmsg), "hydro_substep_dev_cache_pack_first: sparse H2D recovery fence failed: %s", e.what());
                                            gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
                                        } catch(...) {
                                            gizmo_fatal_hard_exit_reviewed(90009003, "hydro_substep_dev_cache_pack_first: sparse H2D recovery fence failed",
                                                                           __FILE__, __LINE__, __FUNCTION__);
                                        }
                                        gizmo_gpu_free_device_unfenced(d_chunk[1]);
                                        gizmo_gpu_free_device_unfenced(d_chunk[0]);
                                        gizmo_request_controlled_stop(90009001, "hydro_substep_dev_cache_pack_first: sparse H2D transfer failed",
                                                                      __FILE__, __LINE__, __FUNCTION__);
                                        hydro_substep_cells_release(true, /*free_dev_pool=*/true);
                                        return 0;
                                    }
                                    gizmo_gpu_free_device_unfenced(d_chunk[1]);
                                    gizmo_gpu_free_device_unfenced(d_chunk[0]);
                                    if(!used_sort_dedup) {
                                        g_substep_touch_ht_mask = hash_mask;
                                        g_substep_touch_ht_probe = probe_lim;
                                    } else {
                                        g_substep_touch_ht.clear();
                                        g_substep_touch_ht_mask = 0u;
                                        g_substep_touch_ht_probe = 0u;
                                    }
                                    g_substep_touch_active = 1;
                                    used_sparse = 1;
                                } else {
                                    if(d_chunk[1]) {gizmo_gpu_free_device_unfenced(d_chunk[1]);}
                                    if(d_chunk[0]) {gizmo_gpu_free_device_unfenced(d_chunk[0]);}
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if(!used_sparse && g_substep_first_sparse_only) {
        /* Sparse-only admission declined dense O(N_gas) fallback: release active first-pass state
         * while retaining the geometry HBM pool (free_dev_geom=false) so subsequent sparse steps
         * stay eligible; hydro_substep_cells_release still enforces the combined pool cap. */
        hydro_substep_first_geom_release(/*keep_row_wakeup=*/false, /*already_fenced=*/false, /*free_dev_geom=*/false);
        if(!g_substep_allow_later_full_pack) {hydro_substep_cells_release();}
        return 0;
    }
    const int need_cap = (n_gas > num_ghosts) ? n_gas : num_ghosts;
    if(!used_sparse && need_cap > 0 && in_place_gpu) {
        /* In-HBM GPU dense pack: zero host-IF reads, zero pinned staging, zero H2D copies. */
        const int n_gas_k = (n_gas > 0) ? n_gas : 0;
        const int n_gh_k  = (num_ghosts > 0) ? num_ghosts : 0;
        const int n_total_pack = n_gas_k + n_gh_k;
        if(n_total_pack > 0) {
            Kokkos::DefaultExecutionSpace exec;
            int dense_err = 0;
            int dense_flags = 0;
            const int kick_rows = prepare_kick && n_rows_all <= n_total_pack
                ? n_rows_all : 0;
            const int *kick_active = transport_substep_device_active();
            const int num_part = NumPart;
            try {
                GIZMO_GPU_ENSURE_ALL_FRESH();
                struct particle_data *P_d = P_host;
                const struct gas_cell_data *CellP_d = CellP_host;
                struct transport_substep_cell_compact *cells = g_substep_dev_cells;
                struct transport_substep_cell_geom *gcells = g_substep_dev_geom_cells;
                const int num_local_k = num_local;
                const uint64_t tb_mask = tb_active_mask;
                Kokkos::parallel_reduce("hydro_substep_pack_first_dense_inplace",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_total_pack),
                    KOKKOS_LAMBDA(const int q, int &flags) {
                        const int idx = (q < n_gas_k) ? q : (num_local_k + (q - n_gas_k));
                        if(q >= n_gas_k && zero_ghost_wakeups) {P_d[idx].wakeup = 0;}
                        if(q < kick_rows) {
                            flags |= transport_kick_row_flag(kick_active[q], P_d, CellP_d, num_part, n_gas_k, n_slots) << 1;
                        }
                        pack_substep_cell_full(cells[idx], idx, P_d, CellP_d);
                        pack_substep_cell_geom(gcells[idx], idx, P_d, CellP_d);
                        if(P_d[idx].Type == 0 && P_d[idx].Mass > 0) {
                            const int tb = (int)P_d[idx].TimeBin;
                            if(tb < 0 || tb >= TIMEBINS || !(((tb_mask >> tb) & 1ULL) != 0ULL)) {
                                flags |= 1;
                            }
                        }
                    }, Kokkos::BOr<int>(dense_flags));
                if(gizmo_gpu_check_last_error("hydro_substep_pack_first_dense_inplace", n_total_pack, 0)) {
                    dense_err = 1;
                }
            } catch(const std::exception &) {
                dense_err = 1;
            }
            if(dense_err) {
                try { exec.fence(g_substep_release_recover_lbl); }
                catch(const std::exception &e) {
                    char fmsg[256];
                    snprintf(fmsg, sizeof(fmsg), "hydro_substep_dev_cache_pack_first: dense in-place recovery fence failed: %s", e.what());
                    gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
                } catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003, "hydro_substep_dev_cache_pack_first: dense in-place recovery fence failed",
                                                   __FILE__, __LINE__, __FUNCTION__);
                }
                gizmo_request_controlled_stop(90009001, "hydro_substep_dev_cache_pack_first: dense in-place pack failed",
                                              __FILE__, __LINE__, __FUNCTION__);
                hydro_substep_first_geom_release(false, true, /*free_dev_geom=*/true);
                hydro_substep_cells_release(true, /*free_dev_pool=*/true);
                return 0;
            }
            any_inactive |= dense_flags & 1;
            g_substep_first_kick_rows = kick_rows;
            g_substep_first_kick_flags = dense_flags >> 1;
            ghost_wakeups_zeroed = zero_ghost_wakeups;
            /* The blocking parallel_reduce above synchronized exec and checked device errors;
             * harvest any deferred warm one-pass long-row metadata without an extra fence. */
            hydro_substep_long_finalize_meta(/*already_fenced=*/true, /*error_already_checked=*/true);
        }
    } else if(!used_sparse && need_cap > 0) {
        void *pin_slots[2] = {NULL, NULL};
        size_t pin_slot_bytes = 0;
        const size_t full_sz = sizeof(struct transport_substep_cell_compact);
        const size_t geom_sz = sizeof(struct transport_substep_cell_geom);
        const size_t pair_sz = full_sz + geom_sz;
        const int can_stream = gizmo_gpu_copy_staging_get_slots(&pin_slots[0], &pin_slots[1], &pin_slot_bytes)
                            && pin_slot_bytes >= pair_sz + 128;
        if(can_stream) {
            const int chunk_max = (int)((pin_slot_bytes - 128) / pair_sz);
            Kokkos::DefaultExecutionSpace exec;
            GizmoGpuEvent ev[2];
            const int have_ev = (ev[0].create() == 0 && ev[1].create() == 0) ? 1 : 0;
            if(!have_ev) {ev[0].destroy(); ev[1].destroy();}
            int slot = 0, in_flight[2] = {0, 0}, ev_ok[2] = {0, 0}, sync_err = 0;
            auto stream_range = [&](int src_base, int dst_base, int total_n) {
                for(int off = 0; off < total_n && !sync_err; off += chunk_max) {
                    const int cnt = (total_n - off < chunk_max) ? (total_n - off) : chunk_max;
                    if(in_flight[slot]) {
                        if(ev_ok[slot]) {
                            if(ev[slot].synchronize() != 0) {sync_err = 1; break;}
                        } else {
                            try { exec.fence("tsub_pack_first_chunk"); }
                            catch(const std::exception &) { sync_err = 1; break; }
                        }
                        in_flight[slot] = 0; ev_ok[slot] = 0;
                    }
                    char *base_p = (char *) pin_slots[slot];
                    struct transport_substep_cell_compact *h_full = (struct transport_substep_cell_compact *) base_p;
                    const size_t geom_off = ((size_t)cnt * full_sz + 63u) & ~(size_t)63u;
                    struct transport_substep_cell_geom *h_geom = (struct transport_substep_cell_geom *)(base_p + geom_off);
                    int chunk_inact = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:chunk_inact) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, cnt))
#endif
                    for(int q = 0; q < cnt; q++) {
                        const int idx = src_base + off + q;
                        pack_substep_cell_full(h_full[q], idx, P_host, CellP_host);
                        pack_substep_cell_geom(h_geom[q], idx, P_host, CellP_host);
                        if(P_host[idx].Type == 0 && P_host[idx].Mass > 0 && !TimeBinActive[P_host[idx].TimeBin]) {
                            chunk_inact |= 1;
                        }
                    }
                    any_inactive |= chunk_inact;
                    try {
                        Kokkos::deep_copy(exec,
                            Kokkos::View<struct transport_substep_cell_compact*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_substep_dev_cells + dst_base + off, (size_t)cnt),
                            Kokkos::View<const struct transport_substep_cell_compact*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_full, (size_t)cnt));
                        Kokkos::deep_copy(exec,
                            Kokkos::View<struct transport_substep_cell_geom*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_substep_dev_geom_cells + dst_base + off, (size_t)cnt),
                            Kokkos::View<const struct transport_substep_cell_geom*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_geom, (size_t)cnt));
                    } catch(const std::exception &) {
                        sync_err = 1;
                        break;
                    }
                    ev_ok[slot] = (have_ev && ev[slot].record(exec) == 0) ? 1 : 0;
                    if(!ev_ok[slot]) {
                        try { exec.fence("tsub_pack_first_rec_fb"); }
                        catch(const std::exception &) { sync_err = 1; break; }
                    }
                    in_flight[slot] = ev_ok[slot];
                    slot ^= 1;
                }
            };
            if(n_gas > 0)      {stream_range(0, 0, n_gas);}
            if(num_ghosts > 0 && !sync_err) {stream_range(num_local, num_local, num_ghosts);}
            if(have_ev) {
                for(int s = 0; s < 2; s++) {
                    if(!sync_err && in_flight[s] && ev_ok[s] && ev[s].synchronize() != 0) {sync_err = 1;}
                }
                ev[0].destroy(); ev[1].destroy();
            } else if(!sync_err && (in_flight[0] || in_flight[1])) {
                try { exec.fence("tsub_pack_first_done"); }
                catch(const std::exception &) { sync_err = 1; }
            }
            if(sync_err) {
                try { exec.fence(g_substep_release_recover_lbl); }
                catch(const std::exception &e) {
                    char fmsg[256];
                    snprintf(fmsg, sizeof(fmsg), "hydro_substep_dev_cache_pack_first: streamed H2D recovery fence failed: %s", e.what());
                    gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
                } catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003, "hydro_substep_dev_cache_pack_first: streamed H2D recovery fence failed",
                                                   __FILE__, __LINE__, __FUNCTION__);
                }
                gizmo_request_controlled_stop(90009001, "hydro_substep_dev_cache_pack_first: streamed H2D transfer failed",
                                              __FILE__, __LINE__, __FUNCTION__);
                hydro_substep_first_geom_release(false, true, /*free_dev_geom=*/true);
                hydro_substep_cells_release(true, /*free_dev_pool=*/true);
                return 0;
            }
        } else {
            if(!g_substep_host_full || g_substep_host_full_cap < need_cap) {
                free(g_substep_host_full);
                g_substep_host_full = (struct transport_substep_cell_compact *) malloc((size_t)need_cap * full_sz);
                g_substep_host_full_cap = g_substep_host_full ? need_cap : 0;
            }
            if(!g_substep_host_geom || g_substep_host_geom_cap < need_cap) {
                free(g_substep_host_geom);
                g_substep_host_geom = (struct transport_substep_cell_geom *) malloc((size_t)need_cap * geom_sz);
                g_substep_host_geom_cap = g_substep_host_geom ? need_cap : 0;
            }
            if(!g_substep_host_full || !g_substep_host_geom) {
                hydro_substep_first_geom_release();
                return 0;
            }
            if(n_gas > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:any_inactive) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_gas))
#endif
                for(int i = 0; i < n_gas; i++) {
                    pack_substep_cell_full(g_substep_host_full[i], i, P_host, CellP_host);
                    pack_substep_cell_geom(g_substep_host_geom[i], i, P_host, CellP_host);
                    if(P_host[i].Type == 0 && P_host[i].Mass > 0 && !TimeBinActive[P_host[i].TimeBin]) {
                        any_inactive |= 1;
                    }
                }
                if(!gizmo_gpu_copy_to_device_staged(g_substep_dev_cells, g_substep_host_full,
                                                    (size_t)n_gas * full_sz)
                   || !gizmo_gpu_copy_to_device_staged(g_substep_dev_geom_cells, g_substep_host_geom,
                                                       (size_t)n_gas * geom_sz)) {
                    hydro_substep_first_geom_release(false, false, /*free_dev_geom=*/true);
                    hydro_substep_cells_release(false, /*free_dev_pool=*/true);
                    return 0;
                }
            }
            if(num_ghosts > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:any_inactive) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, num_ghosts))
#endif
                for(int g = 0; g < num_ghosts; g++) {
                    const int idx = num_local + g;
                    pack_substep_cell_full(g_substep_host_full[g], idx, P_host, CellP_host);
                    pack_substep_cell_geom(g_substep_host_geom[g], idx, P_host, CellP_host);
                    if(P_host[idx].Type == 0 && P_host[idx].Mass > 0 && !TimeBinActive[P_host[idx].TimeBin]) {
                        any_inactive |= 1;
                    }
                }
                if(!gizmo_gpu_copy_to_device_staged(g_substep_dev_cells + num_local, g_substep_host_full,
                                                    (size_t)num_ghosts * full_sz)
                   || !gizmo_gpu_copy_to_device_staged(g_substep_dev_geom_cells + num_local, g_substep_host_geom,
                                                       (size_t)num_ghosts * geom_sz)) {
                    hydro_substep_first_geom_release(false, false, /*free_dev_geom=*/true);
                    hydro_substep_cells_release(false, /*free_dev_pool=*/true);
                    return 0;
                }
            }
        }
    }
    /* Pre-stage persistent wakeup marker buffers BEFORE committing to compact sub-step 0 dispatch,
     * so any allocation failure cleanly declines compact dispatch and falls back to the standard
     * evaluator without leaving flux outputs unwritten. */
    if(any_inactive && g_substep_dev_csr_rows > 0) {
        if(!g_substep_first_any_wakeup) {
            g_substep_first_any_wakeup = (int *) gizmo_gpu_alloc_device(sizeof(int), "tsub_first_any_wk");
        }
        if(!g_substep_first_row_wakeup || g_substep_first_row_wakeup_cap < g_substep_dev_csr_rows) {
            if(g_substep_first_row_wakeup) {
                gizmo_gpu_free_device_unfenced(g_substep_first_row_wakeup);
                g_substep_first_row_wakeup = nullptr;
                g_substep_first_row_wakeup_cap = 0;
            }
            g_substep_first_row_wakeup = (unsigned char *) gizmo_gpu_alloc_device((size_t)g_substep_dev_csr_rows * sizeof(unsigned char), "tsub_first_row_wk");
            if(g_substep_first_row_wakeup) {g_substep_first_row_wakeup_cap = g_substep_dev_csr_rows;}
        }
        if(!g_substep_first_host_any_wakeup) {
            g_substep_first_host_any_wakeup = (int *) gizmo_gpu_alloc_pinned_host((g_substep_host_wakeup_limit + 1) * sizeof(int), "tsub_first_hany");
            if(g_substep_first_host_any_wakeup) {g_substep_first_host_any_wakeup_pinned = 1;}
            else {
                g_substep_first_host_any_wakeup = (int *) malloc((g_substep_host_wakeup_limit + 1) * sizeof(int));
                g_substep_first_host_any_wakeup_pinned = 0;
            }
        }
        if(!g_substep_first_row_wakeup || !g_substep_first_any_wakeup
           || !g_substep_first_host_any_wakeup) {
            hydro_substep_first_geom_release(false, false, /*free_dev_geom=*/true, /*free_wakeup=*/true);
            if(!g_substep_allow_later_full_pack) {hydro_substep_cells_release();}
            return 0;
        }
        g_substep_first_wakeup_live = 1;
        /* Reserve row IDs and a count for stable device compaction. Declining
         * this optional buffer leaves the existing host marker fallback intact. */
        const size_t wake_rows = (size_t)g_substep_dev_csr_rows + 1;
        const size_t wake_bytes = wake_rows * sizeof(int);
        const size_t wake_other = hydro_substep_first_wakeup_dev_bytes()
            - (size_t)g_substep_first_wk_rows_cap * sizeof(int);
        if(in_place_gpu && wake_rows > (size_t)g_substep_first_wk_rows_cap
           && wake_bytes + wake_other <= GIZMO_SUBSTEP_WAKEUP_RETAIN_CAP_BYTES
           && gizmo_device_has_room(wake_bytes, 0.5)) {
            auto *rows = (int *)gizmo_gpu_alloc_device(wake_bytes, "tsub_wk_rows");
            if(rows) {
                if(g_substep_first_wk_rows) {gizmo_gpu_free_device_unfenced(g_substep_first_wk_rows);}
                g_substep_first_wk_rows = rows;
                g_substep_first_wk_rows_cap = (int)wake_rows;
            }
        }
    } else {
        g_substep_first_wakeup_live = 0;
    }
    g_substep_dev_cells_packed = 1;
    g_substep_dirty_prefix_max = 0;
    g_substep_prepacked_act_rows = 0;
    g_substep_ghost_sync_all = 0;
    g_substep_ghost_direct_synced = 0;
    g_substep_host_ghosts_stale = 0;
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    g_substep_direct_dirty_slots.clear();
    g_substep_direct_dirty_class_mask = 0u;
    g_substep_direct_dirty_all_ghosts = false;
#endif
    g_substep_first_any_inactive_local = any_inactive;
    return 1;
#else
    (void)P_host; (void)CellP_host; (void)n_gas; (void)num_local; (void)num_ghosts;
    (void)active_host; (void)n_rows_all; (void)offsets_host; (void)neighbors_host;
    (void)prepare_kick; (void)zero_ghost_wakeups; (void)ghost_wakeups_zeroed;
    return 0;
#endif
}

void hydro_substep_dev_cache_set_direct_ghost_recv(int enabled)
{
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    g_substep_direct_ghost_recv_en = (enabled && g_substep_direct_gh_labels_ready) ? 1 : 0;
#else
    g_substep_direct_ghost_recv_en = enabled ? 1 : 0;
#endif
    if(!g_substep_direct_ghost_recv_en) {g_substep_ghost_direct_synced = 0;}
#else
    (void)enabled;
#endif
}

int hydro_substep_dev_cache_flush_ghosts_to_host(struct gas_cell_data *CellP_host, int num_local, int num_ghosts)
{
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    g_substep_ghost_direct_synced = 0;
    if(!g_substep_host_ghosts_stale) {return 1;}
    if(num_ghosts <= 0) {
        g_substep_host_ghosts_stale = 0;
        g_substep_direct_dirty_slots.clear();
        g_substep_direct_dirty_class_mask = 0u;
        g_substep_direct_dirty_all_ghosts = false;
        return 1;
    }
    if(!CellP_host || !g_substep_dev_cells_active || !g_substep_dev_cells_packed || !g_substep_dev_cells
       || g_substep_dev_dyn_cap <= 0
       || num_local < 0 || (num_local + num_ghosts) > g_substep_dev_cells_slots
       || !hydro_substep_ensure_dev_dyn(g_substep_dev_dyn_cap)
       || !hydro_substep_ensure_host_dyn(g_substep_dev_dyn_cap)) {
        gizmo_request_controlled_stop(7718, "hydro_substep_dev_cache_flush_ghosts_to_host: stale ghosts cannot be flushed without valid device cell cache",
                                      __FILE__, __LINE__, __FUNCTION__);
        hydro_substep_cells_release();
        return 0;
    }
    /* Compacts slots in place without moving buckets; every exit path below calls clear() or release() before any insert/rehash. */
    const int ghost_hi = num_local + num_ghosts;
    size_t write_pos = 0;
    if(g_substep_direct_dirty_all_ghosts) {
        try {
            g_substep_direct_dirty_slots.slots.resize((size_t)num_ghosts);
            for(int g = 0; g < num_ghosts; ++g) {g_substep_direct_dirty_slots.slots[(size_t)g] = num_local + g;}
            write_pos = (size_t)num_ghosts;
        } catch(const std::bad_alloc &) {
            gizmo_request_controlled_stop(7718, "hydro_substep_dev_cache_flush_ghosts_to_host: OOM expanding dirty ghosts",
                                          __FILE__, __LINE__, __FUNCTION__);
            hydro_substep_cells_release();
            return 0;
        }
    } else {
        for(size_t i = 0; i < g_substep_direct_dirty_slots.slots.size(); i++) {
            const int s = g_substep_direct_dirty_slots.slots[i];
            if(s >= num_local && s < ghost_hi) {g_substep_direct_dirty_slots.slots[write_pos++] = s;}
        }
    }
    if(write_pos == 0) {
        g_substep_direct_dirty_slots.clear();
        g_substep_direct_dirty_class_mask = 0u;
        g_substep_direct_dirty_all_ghosts = false;
        g_substep_host_ghosts_stale = 0;
        return 1;
    }
    Kokkos::DefaultExecutionSpace exec;
    auto fail_flush = [&](const char *msg) -> int {
        try { exec.fence(g_substep_flush_gh_err_lbl); }
        catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "%s (recovery fence failed: %s)", msg, e.what());
            gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "hydro_substep_dev_cache_flush_ghosts_to_host: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        g_substep_host_dyn_inflight = 0;
        gizmo_request_controlled_stop(90009001, msg, __FILE__, __LINE__, __FUNCTION__);
        hydro_substep_cells_release(/*already_fenced=*/true);
        return 0;
    };
    if(g_substep_host_dyn_inflight) {
        try { exec.fence(g_substep_flush_gh_reuse_lbl); }
        catch(...) {
            return fail_flush("hydro_substep_dev_cache_flush_ghosts_to_host: staging reuse fence failed");
        }
        g_substep_host_dyn_inflight = 0;
    }
    g_substep_prepacked_act_rows = 0; /* staging below reuses host_dyn; sync_cells repacks from CellP */
    struct transport_substep_ghost_wire_dyn *h_gh = (struct transport_substep_ghost_wire_dyn *)g_substep_host_dyn;
    struct transport_substep_ghost_wire_dyn *d_gh = (struct transport_substep_ghost_wire_dyn *)g_substep_dev_dyn;
    const struct transport_substep_cell_compact *cells = g_substep_dev_cells;
    const int max_slots = g_substep_dev_cells_slots;
    const size_t chunk_cap = (size_t)g_substep_dev_dyn_cap;
    const int *dirty = g_substep_direct_dirty_slots.slots.data();
    const bool flush_in_place_gpu = (gizmo_particle_storage_is_device_resident() != 0
                                     && CellP_host == CellP);
    if(flush_in_place_gpu) {
        const size_t idx_chunk_cap = ((size_t)g_substep_dev_dyn_cap * sizeof(struct transport_substep_cell_dyn)) / sizeof(int);
        int *h_idx = (int *)g_substep_host_dyn;
        int *d_idx = (int *)g_substep_dev_dyn;
        struct gas_cell_data *CellP_d = CellP_host;
        for(size_t off = 0; off < write_pos; off += idx_chunk_cap) {
            const int cnt = (int)((write_pos - off < idx_chunk_cap) ? (write_pos - off) : idx_chunk_cap);
            if(off > 0) {
                try { exec.fence(g_substep_flush_gh_reuse_lbl); }
                catch(...) { return fail_flush("hydro_substep_dev_cache_flush_ghosts_to_host: in-place reuse fence failed"); }
            }
            memcpy(h_idx, dirty + off, (size_t)cnt * sizeof(int));
            if(g_substep_host_dyn_pinned) {
                try {
                    Kokkos::deep_copy(exec,
                        Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_idx, (size_t)cnt),
                        Kokkos::View<const int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_idx, (size_t)cnt));
                } catch(const std::exception &) {
                    return fail_flush("hydro_substep_dev_cache_flush_ghosts_to_host: in-place slot H2D failed");
                }
            } else {
                if(!gizmo_gpu_copy_to_device_staged(d_idx, h_idx, (size_t)cnt * sizeof(int))) {
                    return fail_flush("hydro_substep_dev_cache_flush_ghosts_to_host: in-place staged slot H2D failed");
                }
            }
            try {
                const int *s_arr = d_idx;
                Kokkos::parallel_for("hydro_substep_flush_ghosts_inplace",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, cnt),
                    KOKKOS_LAMBDA(const int q) {
                        const int s = s_arr[q];
                        if(s < num_local || s >= ghost_hi || s >= max_slots) {return;}
                        const struct transport_substep_cell_compact &src = cells[s];
                        struct gas_cell_data &dst = CellP_d[s];
                        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                            dst.Rad_E_gamma_Pred[kf] = (MyFloat)src.Rad_E_gamma_Pred[kf];
                            dst.Rad_Flux_Pred[kf]    = Vec3<MyFloat>{(MyFloat)src.Rad_Flux_Pred[kf][0],
                                                                     (MyFloat)src.Rad_Flux_Pred[kf][1],
                                                                     (MyFloat)src.Rad_Flux_Pred[kf][2]};
                        }
                        dst.Rad_Kappa[RT_FREQ_BIN_INFRARED] = (MyFloat)src.Rad_Kappa[RT_FREQ_BIN_INFRARED];
                        dst.Radiation_Temperature           = (MyFloat)src.Radiation_Temperature;
                    });
            } catch(const std::exception &) {
                return fail_flush("hydro_substep_dev_cache_flush_ghosts_to_host: in-place flush kernel failed");
            }
        }
        try { exec.fence(g_substep_flush_gh_dl_lbl); }
        catch(...) { return fail_flush("hydro_substep_dev_cache_flush_ghosts_to_host: in-place completion fence failed"); }
        if(gizmo_gpu_check_last_error("hydro_substep_flush_ghosts_inplace", (int)write_pos, 0)) {
            return fail_flush("hydro_substep_dev_cache_flush_ghosts_to_host: in-place kernel error");
        }
    } else {
    for(size_t off = 0; off < write_pos; off += chunk_cap) {
        const int cnt = (int)((write_pos - off < chunk_cap) ? (write_pos - off) : chunk_cap);
        for(int q = 0; q < cnt; q++) {h_gh[q].slot = dirty[off + (size_t)q];}
        if(g_substep_host_dyn_pinned) {
            try {
                Kokkos::View<struct transport_substep_ghost_wire_dyn *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d_v(d_gh, (size_t)cnt);
                Kokkos::View<const struct transport_substep_ghost_wire_dyn *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_v(h_gh, (size_t)cnt);
                Kokkos::deep_copy(exec, d_v, h_v);
            } catch(const std::exception &) {
                return fail_flush("hydro_substep_dev_cache_flush_ghosts_to_host: slot H2D failed");
            }
        } else {
            if(!gizmo_gpu_copy_to_device_staged(d_gh, h_gh, (size_t)cnt * sizeof(struct transport_substep_ghost_wire_dyn))) {
                return fail_flush("hydro_substep_dev_cache_flush_ghosts_to_host: staged slot H2D failed");
            }
        }
        try {
            struct transport_substep_ghost_wire_dyn *gh = d_gh;
            Kokkos::parallel_for("hydro_substep_gather_ghost_wire", cnt, KOKKOS_LAMBDA(int q) {
                const int s = gh[q].slot;
                if(s < 0 || s >= max_slots) {return;}
                const struct transport_substep_cell_compact &src = cells[s];
                struct transport_substep_ghost_wire_dyn &dst = gh[q];
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    dst.Rad_E_gamma_Pred[kf] = (MyFloat)src.Rad_E_gamma_Pred[kf];
                    dst.Rad_Flux_Pred[kf]    = Vec3<MyFloat>{(MyFloat)src.Rad_Flux_Pred[kf][0],
                                                             (MyFloat)src.Rad_Flux_Pred[kf][1],
                                                             (MyFloat)src.Rad_Flux_Pred[kf][2]};
                }
                dst.Rad_Kappa_IR          = (MyFloat)src.Rad_Kappa[RT_FREQ_BIN_INFRARED];
                dst.Radiation_Temperature = (MyFloat)src.Radiation_Temperature;
            });
        } catch(const std::exception &) {
            return fail_flush("hydro_substep_dev_cache_flush_ghosts_to_host: gather kernel launch failed");
        }
        if(g_substep_host_dyn_pinned) {
            try {
                Kokkos::View<struct transport_substep_ghost_wire_dyn *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_v(h_gh, (size_t)cnt);
                Kokkos::View<const struct transport_substep_ghost_wire_dyn *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d_v(d_gh, (size_t)cnt);
                Kokkos::deep_copy(exec, h_v, d_v);
                exec.fence(g_substep_flush_gh_dl_lbl);
            } catch(...) {
                return fail_flush("hydro_substep_dev_cache_flush_ghosts_to_host: pinned D2H failed");
            }
        } else {
            if(!gizmo_gpu_copy_from_device_staged(h_gh, d_gh, (size_t)cnt * sizeof(struct transport_substep_ghost_wire_dyn))) {
                hydro_substep_cells_release(/*already_fenced=*/true);
                return 0;
            }
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, cnt))
#endif
        for(int q = 0; q < cnt; q++) {
            const int s = h_gh[q].slot;
            if(s < num_local || s >= ghost_hi) {continue;}
            struct gas_cell_data &dst = CellP_host[s];
            const struct transport_substep_ghost_wire_dyn &src = h_gh[q];
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                dst.Rad_E_gamma_Pred[kf] = src.Rad_E_gamma_Pred[kf];
                dst.Rad_Flux_Pred[kf]    = src.Rad_Flux_Pred[kf];
            }
            dst.Rad_Kappa[RT_FREQ_BIN_INFRARED] = src.Rad_Kappa_IR;
            dst.Radiation_Temperature           = src.Radiation_Temperature;
        }
    }
    }
    g_substep_direct_dirty_slots.clear();
    g_substep_direct_dirty_class_mask = 0u;
    g_substep_direct_dirty_all_ghosts = false;
    g_substep_host_ghosts_stale = 0;
    return 1;
#else
    (void)CellP_host; (void)num_local; (void)num_ghosts;
    return 1;
#endif
}

int hydro_substep_dev_cache_unpack_ghosts_direct(const int *slots, const char *buf, int n, size_t rb)
{
#ifdef TRANSPORT_SUBSTEP_KICK_COMPACT_HBM
    if(g_substep_pending_pub_count > 0 && n > 0) {
        try {
            Kokkos::DefaultExecutionSpace pub_exec;
            hydro_substep_dev_cache_flush_pending_boundary_publish(pub_exec);
        } catch(...) {
            hydro_substep_dev_cache_clear_pending_boundary_publish();
            gizmo_request_controlled_stop(90009001, "hydro_substep_dev_cache_unpack_ghosts_direct: pending publish failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            return 1;
        }
    }
#endif
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    if(!g_substep_direct_ghost_recv_en || !g_substep_dev_cells_active || !g_substep_dev_cells_packed
       || !g_substep_has_later_rows || g_substep_ghost_sync_all || g_substep_prepacked_act_rows > 0
       || g_substep_dev_dyn_cap <= 0) {
        return 0;
    }
    if(rb != TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE_BYTES) {
        gizmo_request_controlled_stop(7718, "hydro_substep_dev_cache_unpack_ghosts_direct: wire record size mismatch",
                                      __FILE__, __LINE__, __FUNCTION__);
        g_substep_ghost_direct_synced = 1;
        return 1;
    }
    if(n < 0 || g_substep_dev_dyn_cap <= 0) {
        g_substep_ghost_direct_synced = 0;
        g_substep_ghost_sync_all = 1;
        return 0;
    }
    if(n == 0) {
        g_substep_ghost_direct_synced = 1;
        return 1;
    }
    if(!slots || !buf) {
        g_substep_ghost_direct_synced = 0;
        g_substep_ghost_sync_all = 1;
        return 0;
    }
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    if(g_substep_touch_active != 0 && !hydro_substep_materialize_touched_ghosts_host()) {
        g_substep_ghost_direct_synced = 0;
        g_substep_ghost_sync_all = 1;
        return 0;
    }
#endif
    const int max_slots = g_substep_dev_cells_slots;
    const bool filter_touched = (g_substep_touch_active != 0);
    std::vector<int> touched_k;
    if(filter_touched) {
        if(g_substep_touched_ghosts.empty()) {
            /* No CSR-touched ghosts on this rank: unpack all incoming ghosts directly on host. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n))
#endif
            for(int k = 0; k < n; k++) {
                const int s = slots[k];
                if(s < 0 || s >= max_slots) {continue;}
                const char *p = buf + (size_t)k * TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE_BYTES;
                transport_substep_direct_ghost_unpack_wire(p, CellP[s].Rad_E_gamma_Pred,
                                                           &CellP[s].Rad_Kappa[RT_FREQ_BIN_INFRARED],
                                                           &CellP[s].Radiation_Temperature,
                                                           CellP[s].Rad_Flux_Pred);
            }
            g_substep_ghost_direct_synced = 1;
            return 1;
        }
        const size_t cap_hint = ((size_t)n < g_substep_touched_ghosts.size())
            ? (size_t)n : g_substep_touched_ghosts.size();
        try {
            touched_k.reserve(cap_hint);
        } catch(const std::bad_alloc &) {
            g_substep_ghost_direct_synced = 0;
            g_substep_ghost_sync_all = 1;
            return 0;
        }
        const bool use_ht = (!g_substep_touch_ht.empty() && g_substep_touch_ht_probe > 0u);
        const int *tht = g_substep_touch_ht.data();
        const uint32_t tmask = g_substep_touch_ht_mask;
        const uint32_t tprobe = g_substep_touch_ht_probe;
        const int *tg_beg = g_substep_touched_ghosts.data();
        const int *tg_end = tg_beg + g_substep_touched_ghosts.size();
        /* Classify and unpack non-CSR-touched ghosts in bounded stack chunks (zero O(n)
         * heap allocation): each incoming record is looked up ONCE in O(1), non-touched
         * ghosts unpack directly on host, and touched indices append to touched_k. */
        static constexpr int GH_CLASSIFY_CHUNK = 16384;
        unsigned char chunk_touched[GH_CLASSIFY_CHUNK];
        for(int base = 0; base < n; ) {
            const int cnt = ((n - base) < GH_CLASSIFY_CHUNK) ? (n - base) : GH_CLASSIFY_CHUNK;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, cnt))
#endif
            for(int c = 0; c < cnt; c++) {
                const int k = base + c;
                const int s = slots[k];
                if(s < 0 || s >= max_slots) {chunk_touched[c] = 0; continue;}
                bool hit = false;
                if(use_ht) {
                    uint32_t idx = gizmo_hash_slot_u32(s) & tmask;
                    for(uint32_t p = 0; p < tprobe; p++) {
                        const int cur = tht[idx];
                        if(cur == s) {hit = true; break;}
                        if(cur == -1) {break;}
                        idx = (idx + 1u) & tmask;
                    }
                } else if(tg_beg < tg_end) {
                    hit = std::binary_search(tg_beg, tg_end, s);
                }
                if(hit) {
                    chunk_touched[c] = 1;
                } else {
                    chunk_touched[c] = 0;
                    const char *p = buf + (size_t)k * TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE_BYTES;
                    transport_substep_direct_ghost_unpack_wire(p, CellP[s].Rad_E_gamma_Pred,
                                                               &CellP[s].Rad_Kappa[RT_FREQ_BIN_INFRARED],
                                                               &CellP[s].Radiation_Temperature,
                                                               CellP[s].Rad_Flux_Pred);
                }
            }
            for(int c = 0; c < cnt; c++) {
                if(chunk_touched[c]) {
                    try { touched_k.push_back(base + c); }
                    catch(const std::bad_alloc &) {
                        g_substep_ghost_direct_synced = 0;
                        g_substep_ghost_sync_all = 1;
                        return 0;
                    }
                }
            }
            base += cnt;
        }
        if(touched_k.empty()) {
            g_substep_ghost_direct_synced = 1;
            return 1;
        }
    }
    const int n_dev = filter_touched ? (int)touched_k.size() : n;
    if(n_dev > 0) {
        if(!hydro_substep_ensure_dev_dyn(g_substep_dev_dyn_cap)
           || !hydro_substep_ensure_host_dyn(g_substep_dev_dyn_cap)) {
            g_substep_ghost_direct_synced = 0;
            g_substep_ghost_sync_all = 1;
            return 0;
        }
        try { g_substep_direct_dirty_slots.reserve_for((size_t)n_dev); }
        catch(const std::bad_alloc &) {
            g_substep_ghost_direct_synced = 0;
            g_substep_ghost_sync_all = 1;
            return 0;
        }
    }
    Kokkos::DefaultExecutionSpace exec;
    auto fail_direct_recv = [&](const char *msg) -> int {
        try { exec.fence(g_substep_direct_gh_err_lbl); }
        catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "%s (recovery fence failed: %s)", msg, e.what());
            gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "hydro_substep_dev_cache_unpack_ghosts_direct: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        g_substep_host_dyn_inflight = 0;
        gizmo_request_controlled_stop(90009001, msg, __FILE__, __LINE__, __FUNCTION__);
        g_substep_ghost_direct_synced = 1;
        return 1; /* handled via controlled stop; never throw across MPI P2P boundary */
    };
    struct transport_substep_ghost_wire_dyn *h_gh = (struct transport_substep_ghost_wire_dyn *)g_substep_host_dyn;
    struct transport_substep_ghost_wire_dyn *d_gh = (struct transport_substep_ghost_wire_dyn *)g_substep_dev_dyn;
    const int chunk_cap = g_substep_dev_dyn_cap;
    const int *tk_ptr = filter_touched ? touched_k.data() : nullptr;
    for(int off = 0; off < n_dev; ) {
        const int cnt = (n_dev - off < chunk_cap) ? (n_dev - off) : chunk_cap;
        if(g_substep_host_dyn_inflight || off > 0) {
            try { exec.fence(g_substep_direct_gh_reuse_lbl); }
            catch(...) {
                return fail_direct_recv("hydro_substep_dev_cache_unpack_ghosts_direct: staging reuse fence failed");
            }
            g_substep_host_dyn_inflight = 0;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, cnt))
#endif
        for(int k = 0; k < cnt; k++) {
            const int src_k = tk_ptr ? tk_ptr[off + k] : (off + k);
            const int s = slots[src_k];
            h_gh[k].slot = (s >= 0 && s < max_slots) ? s : -1;
            if(h_gh[k].slot < 0) {continue;}
            const char *p = buf + (size_t)src_k * TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE_BYTES;
            transport_substep_direct_ghost_unpack_wire(p, h_gh[k].Rad_E_gamma_Pred, &h_gh[k].Rad_Kappa_IR,
                                                       &h_gh[k].Radiation_Temperature, h_gh[k].Rad_Flux_Pred);
        }
        if(g_substep_host_dyn_pinned) {
            try {
                Kokkos::View<struct transport_substep_ghost_wire_dyn *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d_v(d_gh, (size_t)cnt);
                Kokkos::View<const struct transport_substep_ghost_wire_dyn *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_v(h_gh, (size_t)cnt);
                Kokkos::deep_copy(exec, d_v, h_v);
                g_substep_host_dyn_inflight = 1;
            } catch(const std::exception &) {
                return fail_direct_recv("hydro_substep_dev_cache_unpack_ghosts_direct: pinned H2D failed");
            }
        } else {
            if(!gizmo_gpu_copy_to_device_staged(d_gh, h_gh, (size_t)cnt * sizeof(struct transport_substep_ghost_wire_dyn))) {
                return fail_direct_recv("hydro_substep_dev_cache_unpack_ghosts_direct: staged H2D failed");
            }
            g_substep_host_dyn_inflight = 0;
        }
        try {
            struct transport_substep_cell_compact *cells = g_substep_dev_cells;
            const struct transport_substep_ghost_wire_dyn *gh = d_gh;
            Kokkos::parallel_for("hydro_substep_scatter_ghost_wire", cnt, KOKKOS_LAMBDA(int q) {
                const int s = gh[q].slot;
                if(s < 0 || s >= max_slots) {return;}
                struct transport_substep_cell_compact &dst = cells[s];
                const struct transport_substep_ghost_wire_dyn &src = gh[q];
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    dst.Rad_E_gamma_Pred[kf] = src.Rad_E_gamma_Pred[kf];
                    dst.Rad_Flux_Pred[kf]    = src.Rad_Flux_Pred[kf];
                }
                dst.Rad_Kappa[RT_FREQ_BIN_INFRARED] = src.Rad_Kappa_IR;
                dst.Radiation_Temperature           = src.Radiation_Temperature;
            });
        } catch(const std::exception &) {
            return fail_direct_recv("hydro_substep_dev_cache_unpack_ghosts_direct: scatter kernel launch failed");
        }
        off += cnt;
    }
    for(int m = 0; m < n_dev; m++) {
        const int src_k = tk_ptr ? tk_ptr[m] : m;
        const int s = slots[src_k];
        if(s >= 0 && s < max_slots) {g_substep_direct_dirty_slots.insert_unchecked(s);}
    }
    g_substep_ghost_direct_synced = 1;
    g_substep_host_ghosts_stale   = 1;
    return 1;
#else
    (void)slots; (void)buf; (void)n; (void)rb;
    return 0;
#endif
}

int hydro_substep_dev_cache_can_pack_ghosts_device_pre_kick(void)
{
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    return (g_substep_direct_gh_labels_ready && g_substep_dev_cells_active && g_substep_dev_cells_packed
            && g_substep_dev_cells != nullptr && g_substep_has_later_rows
            && g_substep_prepacked_act_rows == 0) ? 1 : 0;
#else
    return 0;
#endif
}

int hydro_substep_dev_cache_can_pack_ghosts_device(void)
{
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    return (hydro_substep_dev_cache_can_pack_ghosts_device_pre_kick()
            && transport_substep_kick_hbm_is_active()) ? 1 : 0;
#else
    return 0;
#endif
}

int hydro_substep_dev_cache_pack_ghosts_device_enqueue(const Kokkos::DefaultExecutionSpace &exec,
                                                       const int *d_slots, char *d_buf, int n, size_t rb)
{
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    if(!hydro_substep_dev_cache_can_pack_ghosts_device()) {return 0;}
    if(rb != TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE_BYTES) {return 0;}
    if(n == 0) {return 1;}
    if(!d_slots || !d_buf || n < 0) {return 0;}
#ifdef TRANSPORT_SUBSTEP_KICK_COMPACT_HBM
    if(g_substep_pending_pub_count > 0) {
        try { hydro_substep_dev_cache_flush_pending_boundary_publish(exec); }
        catch(...) {
            hydro_substep_dev_cache_clear_pending_boundary_publish();
            return -1;
        }
    }
#endif
    const struct transport_substep_cell_compact *cells = g_substep_dev_cells;
    const int max_slots = g_substep_dev_cells_slots;
    struct transport_substep_direct_ghost_wire_rec *d_wire =
        (struct transport_substep_direct_ghost_wire_rec *)d_buf;
    try {
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace> policy(exec, 0, n);
        Kokkos::parallel_for(g_substep_pack_gh_dev_lbl, policy, KOKKOS_LAMBDA(int k) {
            const int s = d_slots[k];
            struct transport_substep_direct_ghost_wire_rec &dst = d_wire[k];
            if(s < 0 || s >= max_slots) {
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    dst.Rad_E_gamma_Pred[kf] = (MyFloat)0.0;
                    dst.Rad_Flux_Pred[kf]    = Vec3<MyFloat>{(MyFloat)0.0, (MyFloat)0.0, (MyFloat)0.0};
                }
                dst.Rad_Kappa_IR          = (MyFloat)0.0;
                dst.Radiation_Temperature = (MyFloat)0.0;
                return;
            }
            const struct transport_substep_cell_compact &src = cells[s];
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                dst.Rad_E_gamma_Pred[kf] = (MyFloat)src.Rad_E_gamma_Pred[kf];
                dst.Rad_Flux_Pred[kf]    = Vec3<MyFloat>{(MyFloat)src.Rad_Flux_Pred[kf][0],
                                                         (MyFloat)src.Rad_Flux_Pred[kf][1],
                                                         (MyFloat)src.Rad_Flux_Pred[kf][2]};
            }
            dst.Rad_Kappa_IR          = (MyFloat)src.Rad_Kappa[RT_FREQ_BIN_INFRARED];
            dst.Radiation_Temperature = (MyFloat)src.Radiation_Temperature;
        });
    } catch(...) {
        return -1;
    }
    return 1;
#else
    (void)exec; (void)d_slots; (void)d_buf; (void)n; (void)rb;
    return 0;
#endif
}

int hydro_substep_dev_cache_pack_ghosts_device(const int *d_slots, char *d_buf, int n, size_t rb)
{
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    if(!hydro_substep_dev_cache_can_pack_ghosts_device()) {return 0;}
    /* Probe or call for a non-matching record layout declines cleanly to host-staged packing. */
    if(rb != TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE_BYTES) {return 0;}
    if(n == 0) {return 1;} /* probe: ready */
    if(!d_slots || !d_buf || n < 0) {return 0;}
    Kokkos::DefaultExecutionSpace exec;
    try {
        const int enq_rc = hydro_substep_dev_cache_pack_ghosts_device_enqueue(exec, d_slots, d_buf, n, rb);
        if(enq_rc <= 0) {
            if(enq_rc == 0) {return 0;}
            throw std::runtime_error("pack_ghosts_device_enqueue failed");
        }
        /* Piggyback the 8-byte kick warn-flag D2H behind the same single fence required before GPU-aware MPI_Isend. */
        transport_substep_kick_hbm_copy_warn_async();
        exec.fence(g_substep_pack_gh_dev_fence_lbl);
    } catch(...) {
        try { exec.fence(g_substep_direct_gh_err_lbl); }
        catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "hydro_substep_dev_cache_pack_ghosts_device: recovery fence failed: %s", e.what());
            gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "hydro_substep_dev_cache_pack_ghosts_device: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        hydro_substep_dev_cache_note_stream_fenced();
        gizmo_request_controlled_stop(90009001, "hydro_substep_dev_cache_pack_ghosts_device: device pack or fence failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    if(hydro_substep_dev_cache_note_stream_fenced() != 0) {
        return -1;
    }
    if(transport_substep_kick_hbm_check_warn_fenced() == 0) {
        return -1;
    }
    return 1;
#else
    (void)d_slots; (void)d_buf; (void)n; (void)rb;
    return 0;
#endif
}

int hydro_substep_dev_cache_unpack_ghosts_device_on_exec(const Kokkos::DefaultExecutionSpace &exec_in,
                                                         const int *d_slots, const char *d_buf, int n,
                                                         size_t rb, const int *h_slots, int class_id)
{
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    if(n == -2) {
        /* Drain any prior async device unpack reading d_recv_buf before MPI_Irecv overwrites it.
         * Also flush any deferred boundary publish before a host fallback or fence. */
        transport_substep_kick_drain_dual_streams("tsub_ghost_unpack_drain");
#ifdef TRANSPORT_SUBSTEP_KICK_COMPACT_HBM
        if(g_substep_pending_pub_count > 0) {
            try {
                Kokkos::DefaultExecutionSpace pub_exec;
                hydro_substep_dev_cache_flush_pending_boundary_publish(pub_exec);
            } catch(...) {
                hydro_substep_dev_cache_clear_pending_boundary_publish();
                gizmo_request_controlled_stop(90009001, "hydro_substep_dev_cache_unpack_ghosts_device: pending publish failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
        }
#endif
        if(g_substep_dev_recv_inflight) {
            Kokkos::DefaultExecutionSpace exec;
            try {
                exec.fence(g_substep_drain_gh_dev_lbl);
            } catch(...) {
                try { exec.fence(g_substep_direct_gh_err_lbl); }
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003, "hydro_substep_dev_cache_unpack_ghosts_device: drain recovery fence failed",
                                                   __FILE__, __LINE__, __FUNCTION__);
                }
                gizmo_request_controlled_stop(90009001, "hydro_substep_dev_cache_unpack_ghosts_device: drain fence failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            hydro_substep_dev_cache_note_stream_fenced();
        }
        return 1;
    }
    if(!g_substep_direct_ghost_recv_en || !g_substep_direct_gh_labels_ready
       || !g_substep_dev_cells_active || !g_substep_dev_cells_packed
       || !g_substep_dev_cells || !g_substep_has_later_rows
       || g_substep_ghost_sync_all || g_substep_prepacked_act_rows > 0) {
        return 0;
    }
    if(rb != TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE_BYTES) {
        if(n == 0) {return 0;}
        gizmo_request_controlled_stop(7718, "hydro_substep_dev_cache_unpack_ghosts_device: wire record size mismatch",
                                      __FILE__, __LINE__, __FUNCTION__);
        g_substep_ghost_direct_synced = 1;
        return 1;
    }
    if(n == 0) {return 1;} /* probe: ready */
    if(!d_slots || !d_buf || n < 0) {
        g_substep_ghost_direct_synced = 0;
        g_substep_ghost_sync_all = 1;
        return 0;
    }
    const int max_slots = g_substep_dev_cells_slots;
    const bool need_dirty_reg = (h_slots != nullptr) && !g_substep_direct_dirty_all_ghosts
                             && ((class_id < 0 || class_id >= 16)
                                 || ((g_substep_direct_dirty_class_mask & (uint16_t)(1u << class_id)) == 0u));
    if(need_dirty_reg) {
        try { g_substep_direct_dirty_slots.reserve_for((size_t)n); }
        catch(const std::bad_alloc &) {
            g_substep_ghost_direct_synced = 0;
            g_substep_ghost_sync_all = 1;
            return 0;
        }
    }
    const Kokkos::DefaultExecutionSpace &exec = exec_in;
    struct transport_substep_cell_compact *cells = g_substep_dev_cells;
    const struct transport_substep_direct_ghost_wire_rec *d_wire =
        (const struct transport_substep_direct_ghost_wire_rec *)d_buf;
#ifdef TRANSPORT_SUBSTEP_KICK_COMPACT_HBM
    const struct transport_substep_kick_ghost_export *kpub = g_substep_pending_pub_buf;
    const int n_pub = g_substep_pending_pub_count;
    const int pub_slots = g_substep_pending_pub_slots;
    hydro_substep_dev_cache_clear_pending_boundary_publish();
#else
    const int n_pub = 0;
#endif
    try {
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace> policy(exec, 0, n + n_pub);
        Kokkos::parallel_for(g_substep_unpack_gh_dev_lbl, policy, KOKKOS_LAMBDA(int k) {
            if(k < n) {
                const int s = d_slots[k];
                if(s < 0 || s >= max_slots) {return;}
                struct transport_substep_cell_compact &dst = cells[s];
                const struct transport_substep_direct_ghost_wire_rec &src = d_wire[k];
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    dst.Rad_E_gamma_Pred[kf] = src.Rad_E_gamma_Pred[kf];
                    dst.Rad_Flux_Pred[kf]    = src.Rad_Flux_Pred[kf];
                }
                dst.Rad_Kappa[RT_FREQ_BIN_INFRARED] = src.Rad_Kappa_IR;
                dst.Radiation_Temperature           = src.Radiation_Temperature;
            }
#ifdef TRANSPORT_SUBSTEP_KICK_COMPACT_HBM
            else if(kpub) {
                const struct transport_substep_kick_ghost_export &src = kpub[k - n];
                if(src.cell_idx >= 0 && src.cell_idx < pub_slots) {
                    struct transport_substep_cell_compact &dst = cells[src.cell_idx];
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        dst.Rad_E_gamma_Pred[kf] = src.Rad_E_gamma_Pred[kf];
                        dst.Rad_Flux_Pred[kf]    = src.Rad_Flux_Pred[kf];
                    }
                    dst.Rad_Kappa[RT_FREQ_BIN_INFRARED] = src.Rad_Kappa_IR;
                    dst.Radiation_Temperature           = src.Radiation_Temperature;
                }
            }
#endif
        });
    } catch(...) {
        try { exec.fence(g_substep_direct_gh_err_lbl); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "hydro_substep_dev_cache_unpack_ghosts_device: scatter recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        hydro_substep_dev_cache_note_stream_fenced();
        gizmo_request_controlled_stop(90009001, "hydro_substep_dev_cache_unpack_ghosts_device: scatter kernel launch failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        g_substep_ghost_direct_synced = 1;
        return 1;
    }
    if(h_slots == nullptr) {
        g_substep_direct_dirty_all_ghosts = true;
    } else if(need_dirty_reg) {
        for(int k = 0; k < n; k++) {
            const int s = h_slots[k];
            if(s >= 0 && s < max_slots) {g_substep_direct_dirty_slots.insert_unchecked(s);}
        }
        if(class_id >= 0 && class_id < 16) {
            g_substep_direct_dirty_class_mask |= (uint16_t)(1u << class_id);
        }
    }
    g_substep_dev_recv_inflight   = 1;
    g_substep_ghost_direct_synced = 1;
    g_substep_host_ghosts_stale   = 1;
    return 1;
#else
    (void)exec_in; (void)d_slots; (void)d_buf; (void)n; (void)rb; (void)h_slots; (void)class_id;
    return 0;
#endif
}

int hydro_substep_dev_cache_unpack_ghosts_device(const int *d_slots, const char *d_buf, int n,
                                                 size_t rb, const int *h_slots, int class_id)
{
    return hydro_substep_dev_cache_unpack_ghosts_device_on_exec(Kokkos::DefaultExecutionSpace(),
                                                                d_slots, d_buf, n, rb, h_slots, class_id);
}

void hydro_substep_dev_cache_sync_cells(struct particle_data *P_host,
                                        struct gas_cell_data *CellP_host,
                                        int n_gas, int num_local, int num_ghosts,
                                        const int *active_indices,
                                        int n_rows_grad_dirty, int n_rows_now,
                                        int filter_active,
                                        const int *slot_stride, int slot_stride_len,
                                        int filter_s_a, int filter_s_b)
{
#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    if(!g_substep_dev_cells_active || g_substep_dev_cells_slots <= 0) {return;}
    if(n_gas > g_substep_dev_cells_slots || (num_local + num_ghosts) > g_substep_dev_cells_slots) {
        hydro_substep_cells_release();
        return;
    }
    const bool in_place_gpu = (gizmo_particle_storage_is_device_resident() != 0
                               && P_host == P && CellP_host == CellP);
    if(!g_substep_dev_cells_packed) {
        if(!g_substep_allow_later_full_pack) {
            hydro_substep_cells_release();
            return;
        }
        if(n_rows_now <= 0) {return;} /* defer initial full pack until this rank actually runs a later substep */
        /* Pack and upload ONLY [0, n_gas) and [num_local, num_local + num_ghosts) via a retained host
         * staging buffer of size max(n_gas, num_ghosts) — skipping the [n_gas, num_local) DM/star hole
         * and eliminating per-step 400 MB malloc/memset/munmap page-fault storms. */
        const int need_cap = (n_gas > num_ghosts) ? n_gas : num_ghosts;
        if(need_cap > 0 && in_place_gpu) {
            const int n_gas_k = (n_gas > 0) ? n_gas : 0;
            const int n_gh_k  = (num_ghosts > 0) ? num_ghosts : 0;
            const int n_total_pack = n_gas_k + n_gh_k;
            if(n_total_pack > 0) {
                Kokkos::DefaultExecutionSpace exec;
                int sync_full_err = 0;
                try {
                    GIZMO_GPU_ENSURE_ALL_FRESH();
                    struct particle_data *P_d = P_host;
                    const struct gas_cell_data *CellP_d = CellP_host;
                    struct transport_substep_cell_compact *cells = g_substep_dev_cells;
                    const int num_local_k = num_local;
                    Kokkos::parallel_for("hydro_substep_sync_full_inplace",
                        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_total_pack),
                        KOKKOS_LAMBDA(const int q) {
                            const int idx = (q < n_gas_k) ? q : (num_local_k + (q - n_gas_k));
                            pack_substep_cell_full(cells[idx], idx, P_d, CellP_d);
                        });
                    if(gizmo_gpu_check_last_error("hydro_substep_sync_full_inplace", n_total_pack, 0)) {
                        sync_full_err = 1;
                    }
                } catch(const std::exception &) {
                    sync_full_err = 1;
                }
                if(sync_full_err) {
                    try { exec.fence(g_substep_release_recover_lbl); }
                    catch(const std::exception &e) {
                        char fmsg[256];
                        snprintf(fmsg, sizeof(fmsg), "hydro_substep_dev_cache_sync_cells: in-place full pack recovery fence failed: %s", e.what());
                        gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
                    } catch(...) {
                        gizmo_fatal_hard_exit_reviewed(90009003, "hydro_substep_dev_cache_sync_cells: in-place full pack recovery fence failed",
                                                       __FILE__, __LINE__, __FUNCTION__);
                    }
                    gizmo_request_controlled_stop(90009001, "hydro_substep_dev_cache_sync_cells: in-place full pack failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                    hydro_substep_cells_release(true, /*free_dev_pool=*/true);
                    return;
                }
            }
        } else if(need_cap > 0) {
            void *pin_slots[2] = {NULL, NULL};
            size_t pin_slot_bytes = 0;
            const size_t full_sz = sizeof(struct transport_substep_cell_compact);
            const int can_stream = gizmo_gpu_copy_staging_get_slots(&pin_slots[0], &pin_slots[1], &pin_slot_bytes)
                                && pin_slot_bytes >= full_sz + 64;
            if(can_stream) {
                const int chunk_max = (int)(pin_slot_bytes / full_sz);
                Kokkos::DefaultExecutionSpace exec;
                GizmoGpuEvent ev[2];
                const int have_ev = (ev[0].create() == 0 && ev[1].create() == 0) ? 1 : 0;
                if(!have_ev) {ev[0].destroy(); ev[1].destroy();}
                int slot = 0, in_flight[2] = {0, 0}, ev_ok[2] = {0, 0}, sync_err = 0;
                auto stream_full = [&](int src_base, int dst_base, int total_n) {
                    for(int off = 0; off < total_n && !sync_err; off += chunk_max) {
                        const int cnt = (total_n - off < chunk_max) ? (total_n - off) : chunk_max;
                        if(in_flight[slot]) {
                            if(ev_ok[slot]) {
                                if(ev[slot].synchronize() != 0) {sync_err = 1; break;}
                            } else {
                                try { exec.fence("tsub_sync_full_chunk"); }
                                catch(const std::exception &) { sync_err = 1; break; }
                            }
                            in_flight[slot] = 0; ev_ok[slot] = 0;
                        }
                        struct transport_substep_cell_compact *h_full = (struct transport_substep_cell_compact *) pin_slots[slot];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, cnt))
#endif
                        for(int q = 0; q < cnt; q++) {
                            pack_substep_cell_full(h_full[q], src_base + off + q, P_host, CellP_host);
                        }
                        try {
                            Kokkos::deep_copy(exec,
                                Kokkos::View<struct transport_substep_cell_compact*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_substep_dev_cells + dst_base + off, (size_t)cnt),
                                Kokkos::View<const struct transport_substep_cell_compact*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_full, (size_t)cnt));
                        } catch(const std::exception &) {
                            sync_err = 1;
                            break;
                        }
                        ev_ok[slot] = (have_ev && ev[slot].record(exec) == 0) ? 1 : 0;
                        if(!ev_ok[slot]) {
                            try { exec.fence("tsub_sync_full_rec_fb"); }
                            catch(const std::exception &) { sync_err = 1; break; }
                        }
                        in_flight[slot] = ev_ok[slot];
                        slot ^= 1;
                    }
                };
                if(n_gas > 0)      {stream_full(0, 0, n_gas);}
                if(num_ghosts > 0 && !sync_err) {stream_full(num_local, num_local, num_ghosts);}
                if(have_ev) {
                    for(int s = 0; s < 2; s++) {
                        if(!sync_err && in_flight[s] && ev_ok[s] && ev[s].synchronize() != 0) {sync_err = 1;}
                    }
                    ev[0].destroy(); ev[1].destroy();
                } else if(!sync_err && (in_flight[0] || in_flight[1])) {
                    try { exec.fence("tsub_sync_full_done"); }
                    catch(const std::exception &) { sync_err = 1; }
                }
                if(sync_err) {
                    try { exec.fence(g_substep_release_recover_lbl); }
                    catch(const std::exception &e) {
                        char fmsg[256];
                        snprintf(fmsg, sizeof(fmsg), "hydro_substep_dev_cache_sync_cells: streamed H2D recovery fence failed: %s", e.what());
                        gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
                    } catch(...) {
                        gizmo_fatal_hard_exit_reviewed(90009003, "hydro_substep_dev_cache_sync_cells: streamed H2D recovery fence failed",
                                                       __FILE__, __LINE__, __FUNCTION__);
                    }
                    gizmo_request_controlled_stop(90009001, "hydro_substep_dev_cache_sync_cells: streamed H2D transfer failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                    hydro_substep_cells_release(true, /*free_dev_pool=*/true);
                    return;
                }
            } else {
                if(!g_substep_host_full || g_substep_host_full_cap < need_cap) {
                    free(g_substep_host_full);
                    g_substep_host_full = (struct transport_substep_cell_compact *) malloc((size_t)need_cap * full_sz);
                    g_substep_host_full_cap = g_substep_host_full ? need_cap : 0;
                }
                if(!g_substep_host_full) {hydro_substep_cells_release(); return;}
                if(n_gas > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_gas))
#endif
                    for(int i = 0; i < n_gas; i++) {
                        pack_substep_cell_full(g_substep_host_full[i], i, P_host, CellP_host);
                    }
                    if(!gizmo_gpu_copy_to_device_staged(g_substep_dev_cells, g_substep_host_full,
                                                        (size_t)n_gas * full_sz)) {
                        hydro_substep_cells_release();
                        return;
                    }
                }
                if(num_ghosts > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, num_ghosts))
#endif
                    for(int g = 0; g < num_ghosts; g++) {
                        pack_substep_cell_full(g_substep_host_full[g], num_local + g, P_host, CellP_host);
                    }
                    if(!gizmo_gpu_copy_to_device_staged(g_substep_dev_cells + num_local, g_substep_host_full,
                                                        (size_t)num_ghosts * full_sz)) {
                        hydro_substep_cells_release();
                        return;
                    }
                }
            }
        }
        g_substep_dev_cells_packed = 1;
        g_substep_dirty_prefix_max = 0;
        g_substep_prepacked_act_rows = 0;
        g_substep_ghost_sync_all = 0;
        g_substep_ghost_direct_synced = 0;
        g_substep_host_ghosts_stale = 0;
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
        g_substep_direct_dirty_slots.clear();
        g_substep_direct_dirty_class_mask = 0u;
        g_substep_direct_dirty_all_ghosts = false;
#endif
        return;
    }
    /* Local rows updated on CPU (e.g. gradient refresh or CPU-fallback kick) must be uploaded;
     * rows updated by transport_subcycle_kick_gpu were already written directly into g_substep_dev_cells. */
    const int direct_synced = g_substep_ghost_direct_synced;
    g_substep_ghost_direct_synced = 0;
    if(!direct_synced && g_substep_host_ghosts_stale) {
        if(!hydro_substep_dev_cache_flush_ghosts_to_host(CellP_host, num_local, num_ghosts)) {
            return;
        }
    }
    if(n_rows_grad_dirty > 0) {
        g_substep_prepacked_act_rows = 0;
        if(n_rows_grad_dirty > g_substep_dirty_prefix_max) {g_substep_dirty_prefix_max = n_rows_grad_dirty;}
    }
    if(n_rows_now <= 0) {
        if(num_ghosts > 0 && !direct_synced) {g_substep_ghost_sync_all = 1;}
        return;
    }

    const int n_act_up = (g_substep_dirty_prefix_max <= g_substep_dev_csr_rows)
        ? g_substep_dirty_prefix_max : g_substep_dev_csr_rows;
    const int n_act_pre = (g_substep_prepacked_act_rows <= n_act_up) ? g_substep_prepacked_act_rows : n_act_up;
    g_substep_dirty_prefix_max = 0;
    g_substep_prepacked_act_rows = 0;

#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    if(!direct_synced && num_ghosts > 0 && g_substep_touch_active != 0) {
        (void)hydro_substep_materialize_touched_ghosts_host();
    }
#endif
    int n_gh_up = 0;
    const int *gh_src_list = nullptr;
    const bool use_touched_ghosts = (g_substep_touch_active != 0);
    const bool stride_filt = (num_ghosts > 0 && filter_active && !g_substep_ghost_sync_all
                              && slot_stride != nullptr && filter_s_a >= 0);
    bool use_ghost_filter = (num_ghosts > 0 && (stride_filt || use_touched_ghosts));
    if(direct_synced) {
        n_gh_up = 0;
        use_ghost_filter = false;
        g_substep_ghost_sync_all = 0;
    } else if(use_ghost_filter) {
        if(!stride_filt) {g_substep_ghost_sync_all = 0;}
        g_substep_ghost_idx_buf.clear();
        try {
            if(use_touched_ghosts) {
                /* O(n_touched_ghosts): iterate ONLY ghosts referenced by this step's CSR. */
                const int n_tg = (int)g_substep_touched_ghosts.size();
                const int *tg = g_substep_touched_ghosts.data();
                for(int q = 0; q < n_tg; q++) {
                    const int idx = tg[q];
                    if(idx < num_local || idx >= num_local + num_ghosts) {continue;}
                    if(stride_filt) {
                        const int st = (idx < slot_stride_len) ? slot_stride[idx] : 0;
                        if(st <= 0) {continue;}
                        if(!(((filter_s_a & (st - 1)) == 0) || (filter_s_b >= 0 && (filter_s_b & (st - 1)) == 0))) {continue;}
                    }
                    g_substep_ghost_idx_buf.push_back(idx);
                }
            } else {
                for(int g = 0; g < num_ghosts; g++) {
                    const int idx = num_local + g;
                    const int st = (idx >= 0 && idx < slot_stride_len) ? slot_stride[idx] : 0;
                    if(st <= 0) {continue;}
                    if(((filter_s_a & (st - 1)) == 0) || (filter_s_b >= 0 && (filter_s_b & (st - 1)) == 0)) {
                        g_substep_ghost_idx_buf.push_back(idx);
                    }
                }
            }
            gh_src_list = g_substep_ghost_idx_buf.data();
            n_gh_up = (int)g_substep_ghost_idx_buf.size();
        } catch(const std::bad_alloc &) {
            g_substep_ghost_idx_buf.clear();
            g_substep_ghost_sync_all = 0;
            if(use_touched_ghosts) {
                /* Zero-alloc sparse fallback: stream directly from existing touched-ghost list. */
                gh_src_list = g_substep_touched_ghosts.data();
                n_gh_up = (int)g_substep_touched_ghosts.size();
            } else {
                use_ghost_filter = false;
                n_gh_up = num_ghosts;
            }
        }
    } else {
        n_gh_up = (num_ghosts > 0) ? num_ghosts : 0;
        g_substep_ghost_sync_all = 0;
    }

    const int n_delta = n_act_up + n_gh_up;
    if(n_delta <= 0) {return;}
    const int chunk_cap = g_substep_dev_dyn_cap;
    if(chunk_cap <= 0 || n_act_up > chunk_cap) {
        hydro_substep_cells_release();
        return;
    }
    /* Pre-construct fence labels before submitting device work so no std::string allocation
     * can throw during recovery under memory pressure. */
    std::string sync_reuse_lbl, sync_err_lbl;
    try {
        sync_reuse_lbl.assign("hydro_substep_sync_dyn_reuse");
        sync_err_lbl.assign("hydro_substep_sync_dyn_err");
    } catch(...) {
        hydro_substep_cells_release();
        return;
    }
    Kokkos::DefaultExecutionSpace exec;
    auto fail_sync_cells = [&](const char *msg) {
        try { exec.fence(sync_err_lbl); }
        catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "%s (recovery fence failed: %s)", msg, e.what());
            gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
        }
        g_substep_host_dyn_inflight = 0;
        gizmo_request_controlled_stop(90009001, msg, __FILE__, __LINE__, __FUNCTION__);
        hydro_substep_cells_release(/*already_fenced=*/true);
    };
    auto upload_and_scatter = [&](int cnt) -> bool {
        if(cnt <= 0) {return true;}
        if(g_substep_host_dyn_pinned) {
            try {
                Kokkos::View<struct transport_substep_cell_dyn *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d_v(g_substep_dev_dyn, (size_t)cnt);
                Kokkos::View<const struct transport_substep_cell_dyn *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_v(g_substep_host_dyn, (size_t)cnt);
                Kokkos::deep_copy(exec, d_v, h_v);
                g_substep_host_dyn_inflight = 1;
            } catch(const std::exception &) {
                fail_sync_cells("hydro_substep_dev_cache_sync_cells: pinned H2D upload failed");
                return false;
            }
        } else {
            if(!gizmo_gpu_copy_to_device_staged(g_substep_dev_dyn, g_substep_host_dyn, (size_t)cnt * sizeof(struct transport_substep_cell_dyn))) {
                hydro_substep_cells_release();
                return false;
            }
            g_substep_host_dyn_inflight = 0;
        }
        /* Fast in-HBM scatter into g_substep_dev_cells (~0.1-0.2 ms at HBM bandwidth). */
        try {
            struct transport_substep_cell_compact *cells = g_substep_dev_cells;
            const struct transport_substep_cell_dyn *dyn = g_substep_dev_dyn;
            const int max_slots = g_substep_dev_cells_slots;
            Kokkos::parallel_for("hydro_substep_scatter_dyn", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, cnt), KOKKOS_LAMBDA(int q) {
                const int s = dyn[q].slot;
                if(s < 0 || s >= max_slots) {return;}
                struct transport_substep_cell_compact &dst = cells[s];
                const struct transport_substep_cell_dyn &src = dyn[q];
                for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                    dst.Rad_E_gamma_Pred[k] = src.Rad_E_gamma_Pred[k];
                    dst.Rad_Flux_Pred[k]    = src.Rad_Flux_Pred[k];
#ifndef TRANSPORT_SUBSTEP_DYN_IR_KAPPA_ONLY
                    dst.Rad_Kappa[k]        = src.Rad_Kappa[k];
#endif
#ifdef RT_FLUXLIMITER
                    dst.Rad_Flux_Limiter[k] = src.Rad_Flux_Limiter[k];
#endif
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    dst.ET[k]               = src.ET[k];
#endif
                }
#ifdef TRANSPORT_SUBSTEP_DYN_IR_KAPPA_ONLY
                dst.Rad_Kappa[RT_FREQ_BIN_INFRARED] = src.Rad_Kappa_IR;
#endif
#ifdef RT_INFRARED
                dst.Radiation_Temperature = src.Radiation_Temperature;
#endif
            });
        } catch(const std::exception &) {
            fail_sync_cells("hydro_substep_dev_cache_sync_cells: scatter kernel launch failed");
            return false;
        }
        return true;
    };
    auto pack_ghost_slice = [&](int g_off, int g_cnt, int dst_base) {
        if(g_cnt <= 0) {return;}
        if(use_ghost_filter && gh_src_list != nullptr) {
            const int *gh_idx = gh_src_list;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, g_cnt))
#endif
            for(int q = 0; q < g_cnt; q++) {
                const int idx = gh_idx[g_off + q];
                const int dst = dst_base + q;
                if(idx >= num_local && idx < num_local + num_ghosts && P_host[idx].Type == 0 && P_host[idx].Mass > 0) {
                    g_substep_host_dyn[dst].slot = idx;
                    pack_substep_cell_dyn(g_substep_host_dyn[dst], CellP_host[idx]);
                } else {
                    g_substep_host_dyn[dst].slot = -1;
                }
            }
        } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, g_cnt))
#endif
            for(int q = 0; q < g_cnt; q++) {
                const int idx = num_local + g_off + q;
                const int dst = dst_base + q;
                if(P_host[idx].Type == 0 && P_host[idx].Mass > 0) {
                    g_substep_host_dyn[dst].slot = idx;
                    pack_substep_cell_dyn(g_substep_host_dyn[dst], CellP_host[idx]);
                } else {
                    g_substep_host_dyn[dst].slot = -1;
                }
            }
        }
    };

    /* Guard pinned host staging buffer against overwrite if the previous sub-step ran
     * asynchronously without a trailing stream fence (e.g. deferred HBM kick with n_exp_now==0). */
    if(in_place_gpu && n_act_pre == 0 && (n_act_up == 0 || transport_substep_device_active() != nullptr)) {
        struct transport_substep_cell_compact *cells = g_substep_dev_cells;
        const struct particle_data *P_d = P_host;
        const struct gas_cell_data *CellP_d = CellP_host;
        const int max_slots = g_substep_dev_cells_slots;
        if(n_act_up > 0 && transport_substep_device_active() != nullptr) {
            try {
                const int *d_act = transport_substep_device_active();
                Kokkos::parallel_for("hydro_substep_sync_act_inplace",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_act_up),
                    KOKKOS_LAMBDA(const int aa) {
                        const int i = d_act[aa];
                        if(i >= 0 && i < max_slots && P_d[i].Type == 0 && P_d[i].Mass > 0) {
                            pack_substep_cell_dyn_into_compact(cells[i], CellP_d[i]);
                        }
                    });
            } catch(const std::exception &) {
                fail_sync_cells("hydro_substep_dev_cache_sync_cells: in-place active sync kernel failed");
                return;
            }
        }
        if(n_gh_up > 0) {
            if(!use_ghost_filter || gh_src_list == nullptr) {
                try {
                    const int num_local_k = num_local;
                    Kokkos::parallel_for("hydro_substep_sync_gh_dense_inplace",
                        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_gh_up),
                        KOKKOS_LAMBDA(const int q) {
                            const int idx = num_local_k + q;
                            if(idx >= 0 && idx < max_slots && P_d[idx].Type == 0 && P_d[idx].Mass > 0) {
                                pack_substep_cell_dyn_into_compact(cells[idx], CellP_d[idx]);
                            }
                        });
                } catch(const std::exception &) {
                    fail_sync_cells("hydro_substep_dev_cache_sync_cells: in-place dense ghost sync kernel failed");
                    return;
                }
            } else {
                if(!hydro_substep_ensure_dev_dyn(chunk_cap) || !hydro_substep_ensure_host_dyn(chunk_cap)) {
                    hydro_substep_cells_release();
                    return;
                }
                const size_t idx_chunk_cap_sz = ((size_t)chunk_cap * sizeof(struct transport_substep_cell_dyn)) / sizeof(int);
                const int idx_chunk_cap = (idx_chunk_cap_sz > (size_t)INT_MAX) ? INT_MAX : (int)idx_chunk_cap_sz;
                int *h_idx = (int *)g_substep_host_dyn;
                int *d_idx = (int *)g_substep_dev_dyn;
                const int ghost_hi = num_local + num_ghosts;
                for(int g_off = 0; g_off < n_gh_up; g_off += idx_chunk_cap) {
                    const int cnt = (n_gh_up - g_off < idx_chunk_cap) ? (n_gh_up - g_off) : idx_chunk_cap;
                    if(g_substep_host_dyn_inflight || g_off > 0) {
                        try { exec.fence(sync_reuse_lbl); }
                        catch(const std::exception &) {
                            fail_sync_cells("hydro_substep_dev_cache_sync_cells: in-place ghost staging fence failed");
                            return;
                        }
                        g_substep_host_dyn_inflight = 0;
                    }
                    memcpy(h_idx, gh_src_list + g_off, (size_t)cnt * sizeof(int));
                    if(g_substep_host_dyn_pinned) {
                        try {
                            Kokkos::deep_copy(exec,
                                Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_idx, (size_t)cnt),
                                Kokkos::View<const int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_idx, (size_t)cnt));
                            g_substep_host_dyn_inflight = 1;
                        } catch(const std::exception &) {
                            fail_sync_cells("hydro_substep_dev_cache_sync_cells: in-place ghost slot H2D failed");
                            return;
                        }
                    } else {
                        if(!gizmo_gpu_copy_to_device_staged(d_idx, h_idx, (size_t)cnt * sizeof(int))) {
                            hydro_substep_cells_release();
                            return;
                        }
                        g_substep_host_dyn_inflight = 0;
                    }
                    try {
                        const int *s_arr = d_idx;
                        const int num_local_k = num_local;
                        Kokkos::parallel_for("hydro_substep_sync_gh_filt_inplace",
                            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, cnt),
                            KOKKOS_LAMBDA(const int q) {
                                const int idx = s_arr[q];
                                if(idx >= num_local_k && idx < ghost_hi && idx < max_slots
                                   && P_d[idx].Type == 0 && P_d[idx].Mass > 0) {
                                    pack_substep_cell_dyn_into_compact(cells[idx], CellP_d[idx]);
                                }
                            });
                    } catch(const std::exception &) {
                        fail_sync_cells("hydro_substep_dev_cache_sync_cells: in-place filtered ghost sync kernel failed");
                        return;
                    }
                }
            }
        }
        /* In-order default stream: hydro_substep_cached_compact_kernel follows on the same stream,
         * and any later host reuse of g_substep_host_dyn or kick flush fences exec first. */
        return;
    }

    if(!hydro_substep_ensure_dev_dyn(chunk_cap) || !hydro_substep_ensure_host_dyn(chunk_cap)) {
        hydro_substep_cells_release();
        return;
    }
    if(g_substep_host_dyn_inflight) {
        try { exec.fence(sync_reuse_lbl); }
        catch(const std::exception &) {
            fail_sync_cells("hydro_substep_dev_cache_sync_cells: staging reuse fence failed");
            return;
        }
        g_substep_host_dyn_inflight = 0;
    }
    if(n_act_up > n_act_pre && active_indices != nullptr) {
        const int n_pack_rem = n_act_up - n_act_pre;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_pack_rem))
#endif
        for(int aa = n_act_pre; aa < n_act_up; aa++) {
            const int i = active_indices[aa];
            if(i >= 0 && i < g_substep_dev_cells_slots && P_host[i].Type == 0 && P_host[i].Mass > 0) {
                g_substep_host_dyn[aa].slot = i;
                pack_substep_cell_dyn(g_substep_host_dyn[aa], CellP_host[i]);
            } else {
                g_substep_host_dyn[aa].slot = -1;
            }
        }
    }
    /* First batch: active prefix (preserving prepacked [0..n_act_pre)) + as many ghosts as fit. */
    const int gh_room_first = chunk_cap - n_act_up;
    const int gh_first = (n_gh_up < gh_room_first) ? n_gh_up : gh_room_first;
    pack_ghost_slice(0, gh_first, n_act_up);
    if(!upload_and_scatter(n_act_up + gh_first)) {return;}
    /* Stream any remaining host-staged ghosts in bounded chunks so sparse-only staging caps
     * never discard the compact cache when direct wire receive declines. */
    for(int g_off = gh_first; g_off < n_gh_up; g_off += chunk_cap) {
        const int cnt = (n_gh_up - g_off < chunk_cap) ? (n_gh_up - g_off) : chunk_cap;
        if(g_substep_host_dyn_inflight) {
            try { exec.fence(sync_reuse_lbl); }
            catch(const std::exception &) {
                fail_sync_cells("hydro_substep_dev_cache_sync_cells: inter-chunk staging fence failed");
                return;
            }
            g_substep_host_dyn_inflight = 0;
        }
        pack_ghost_slice(g_off, cnt, 0);
        if(!upload_and_scatter(cnt)) {return;}
    }
    /* In-order default stream: hydro_substep_cached_compact_kernel follows immediately on the same stream. */
#else
    (void)P_host; (void)CellP_host; (void)n_gas; (void)num_local; (void)num_ghosts;
    (void)active_indices; (void)n_rows_grad_dirty; (void)n_rows_now;
    (void)filter_active; (void)slot_stride; (void)slot_stride_len; (void)filter_s_a; (void)filter_s_b;
#endif
}

extern "C" void hydro_substep_zero_ghost_wakeup_gpu(int num_local, int num_ghosts, int run_on_host, int allow_async)
{
    if(num_ghosts <= 0) {return;}
    if(!run_on_host && gizmo_particle_storage_device_reads_in_place() != 0
       && gizmo_gpu_default_space_is_host() == 0
       && (!gizmo_gpu_memory_is_host_coherent()
           || gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, num_ghosts))) {
        struct particle_data *P_d = P;
        const int base = num_local;
        particle_arena::DevicePhase zero_phase =
            particle_arena::device_begin(0, particle_arena::fields(particle_arena::FG_TIMEBIN), "hydro_substep_zero_ghost_wakeup");
        bool launched = false;
        try {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            Kokkos::DefaultExecutionSpace exec;
            launched = true;
            Kokkos::parallel_for("hydro_substep_zero_ghost_wakeup",
                Kokkos::RangePolicy<>(exec, 0, num_ghosts),
                KOKKOS_LAMBDA(const int g) {
                    P_d[base + g].wakeup = 0;
                });
            if(allow_async) {
                /* Launch-only check: stream-ordered with hydro_evaluate_gpu on the default
                 * execution space; never read __managed__ sentinel or fall back to host unfenced. */
                if(!gizmo_gpu_check_launch_error("hydro_substep_zero_ghost_wakeup", num_ghosts)) {
                    g_substep_wakeup_zero_pending = 1;
                    particle_arena::device_end(zero_phase);
                    return;
                }
                exec.fence("hydro_substep_zero_ghost_wakeup_launch_err_fence");
                g_substep_wakeup_zero_pending = 0;
            } else {
                exec.fence("hydro_substep_zero_ghost_wakeup_fence");
                g_substep_wakeup_zero_pending = 0;
                if(!gizmo_gpu_check_last_error("hydro_substep_zero_ghost_wakeup", num_ghosts, 0)) {
                    particle_arena::device_end(zero_phase);
                    return;
                }
            }
        } catch(...) {
            try { Kokkos::fence("hydro_substep_zero_ghost_wakeup_recover"); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "hydro_substep_zero_ghost_wakeup_gpu: recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            g_substep_wakeup_zero_pending = 0;
        }
        if(launched) {particle_arena::device_end(zero_phase);}
        else {particle_arena::device_cancel(zero_phase);}
    }
    hydro_substep_wakeup_zero_drain_if_pending();
    particle_arena::wait_host_ready(particle_arena::fields(particle_arena::FG_TIMEBIN), "hydro_substep_zero_ghost_wakeup_host");
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, num_ghosts))
#endif
    for(int g = 0; g < num_ghosts; g++) {P[num_local + g].wakeup = 0;}
    particle_arena::note_host_write(particle_arena::fields(particle_arena::FG_TIMEBIN));
}

#ifdef TRANSPORT_SUBCYCLE
static bool g_transport_setup_pending = false;

void transport_subcycle_gpu_finish_setup(void)
{
    if(g_transport_setup_pending || g_transport_substep_async_pending) {
        const bool was_async = g_transport_substep_async_pending;
        // The pending restore unpack, transport-dt, own-step, and deferred substep kernels use the default stream.
        hydro_substep_release_fence_checked("tsub_setup_publish", "transport_subcycle_gpu_finish_setup",
                                             /*default_stream_only=*/true);
        gpu_finish_second_halfstep_kick(/*drained=*/true);
        ghost_plan_device_recv_fenced();
        if(was_async && gizmo_gpu_check_last_error("transport_subcycle_gpu_finish_setup", 0, 0) != 0) {
            gizmo_request_controlled_stop(90009001,
                "transport_subcycle_gpu_finish_setup: deferred substep kernel GPU error",
                __FILE__, __LINE__, __FUNCTION__);
        }
        g_transport_setup_pending = false;
        g_transport_substep_async_pending = false;
    }
}
#endif

struct TsubArenaGeomReadGuard {
    particle_arena::DevicePhase phase;
    explicit TsubArenaGeomReadGuard(const char *site)
        : phase(particle_arena::device_begin(particle_arena::fields(particle_arena::FG_GEOM), 0, site)) {}
    ~TsubArenaGeomReadGuard() {particle_arena::device_end(phase);}
};

struct TsubSubseqInUseGuard {
    int prev;
    TsubSubseqInUseGuard() : prev(g_tsub_subseq_in_use) {g_tsub_subseq_in_use = 1;}
    ~TsubSubseqInUseGuard() {g_tsub_subseq_in_use = prev;}
};

int transport_subcycle_check_kept_alive_gpu(const int *kept, int n_kept, int &all_alive)
{
    all_alive = 0;
    if(n_kept <= 0) {all_alive = 1; return 1;}
    if(!kept || gizmo_particle_storage_device_reads_in_place() == 0
       || gizmo_gpu_default_space_is_host() != 0) {
        return 0;
    }
    TsubSubseqInUseGuard subseq_guard;
    if(!tsub_subseq_ensure_flag()) {return 0;}
    const int num_part = NumPart;
    TsubArenaGeomReadGuard arena_guard("tsub_check_kept_alive");
    try {
        const particle_data *p = arena_guard.phase.p ? arena_guard.phase.p : P;
        const Kokkos::DefaultExecutionSpace exec;
        using Device = GIZMO_KOKKOS_DEVICE_SPACE;
        constexpr bool tsub_pin_dev_ok =
            Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
        int *flag_dev = g_tsub_subseq_flag_dev;
        int *flag_pin = g_tsub_subseq_flag_pin;
        int *flag_out = tsub_pin_dev_ok ? flag_pin : flag_dev;
        *flag_pin = 0;
        if constexpr (!tsub_pin_dev_ok) {
            Kokkos::deep_copy(exec,
                              Kokkos::View<int, Device, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(flag_dev),
                              Kokkos::View<const int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(flag_pin));
        }
        Kokkos::parallel_for("tsub_check_kept_alive", Kokkos::RangePolicy<>(exec, 0, n_kept),
            KOKKOS_LAMBDA(int a) {
                const int i = kept[a];
                if(i < 0 || i >= num_part || p[i].Type != 0 || !(p[i].Mass > 0)) {
                    Kokkos::atomic_store(flag_out, 1);
                }
            });
        if constexpr (!tsub_pin_dev_ok) {
            Kokkos::deep_copy(exec,
                              Kokkos::View<int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(flag_pin),
                              Kokkos::View<const int, Device, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(flag_dev));
        }
        exec.fence("tsub_check_kept_alive_fence");
        if(gizmo_gpu_check_last_error("tsub_check_kept_alive", n_kept, 0)) {return -1;}
        all_alive = (*flag_pin == 0) ? 1 : 0;
        return 1;
    } catch(const std::exception &e) {
        try { Kokkos::fence("tsub_check_kept_alive_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_subcycle_check_kept_alive_gpu: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, e.what(), __FILE__, __LINE__, __FUNCTION__);
        return -1;
    } catch(...) {
        try { Kokkos::fence("tsub_check_kept_alive_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_subcycle_check_kept_alive_gpu: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_subcycle_check_kept_alive_gpu: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
}

bool transport_subcycle_check_resident_active_subseq(const int *active, int n_active,
                                                    const int *kept, int n_kept,
                                                    int &ok, int &pruned)
{
    if((n_active && !active) || (n_kept && !kept)) {return false;}
    if(!n_active && !n_kept) {
        ok = 1;
        pruned = 0;
        return true;
    }
    if(n_active == INT_MAX || n_kept == INT_MAX) {return false;}
    const int num_part = NumPart;
    using Device = GIZMO_KOKKOS_DEVICE_SPACE;
    TsubSubseqInUseGuard subseq_guard;
    TsubArenaGeomReadGuard arena_guard("tsub_check_resident_subseq");
    Kokkos::View<int *, Device> live_tmp;
    int result = 0;
    try {
        const particle_data *p = arena_guard.phase.p ? arena_guard.phase.p : P;
        const Kokkos::DefaultExecutionSpace exec;
        const bool have_flag_pool = (gizmo_gpu_default_space_is_host() == 0) && tsub_subseq_ensure_flag();
        if(n_active == n_kept) {
            int mismatch = 0;
            if(have_flag_pool) {
                constexpr bool tsub_pin_dev_ok =
                    Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
                int *flag_dev = g_tsub_subseq_flag_dev;
                int *flag_pin = g_tsub_subseq_flag_pin;
                int *flag_out = tsub_pin_dev_ok ? flag_pin : flag_dev;
                *flag_pin = 0;
                if constexpr (!tsub_pin_dev_ok) {
                    Kokkos::deep_copy(exec,
                                      Kokkos::View<int, Device, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(flag_dev),
                                      Kokkos::View<const int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(flag_pin));
                }
                Kokkos::parallel_for("tsub_check_kept_rows", Kokkos::RangePolicy<>(exec, 0, n_kept),
                    KOKKOS_LAMBDA(int a) {
                        const int i = active[a];
                        if(i != kept[a] || i < 0 || i >= num_part || p[i].Type != 0 || !(p[i].Mass > 0)) {
                            Kokkos::atomic_store(flag_out, 1);
                        }
                    });
                if constexpr (!tsub_pin_dev_ok) {
                    Kokkos::deep_copy(exec,
                                      Kokkos::View<int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(flag_pin),
                                      Kokkos::View<const int, Device, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(flag_dev));
                }
                exec.fence("tsub_check_kept_rows_fence");
                if(gizmo_gpu_check_last_error("tsub_check_kept_rows", n_kept, 0)) {return false;}
                mismatch = *flag_pin;
            } else {
                Kokkos::parallel_reduce("tsub_check_kept_rows", Kokkos::RangePolicy<>(exec, 0, n_kept),
                    KOKKOS_LAMBDA(int a, int &bad) {
                        const int i = active[a];
                        if(i != kept[a] || i < 0 || i >= num_part || p[i].Type != 0 || !(p[i].Mass > 0)) {bad |= 1;}
                    }, Kokkos::BOr<int>(mismatch));
                if(gizmo_gpu_check_last_error("tsub_check_kept_rows", n_kept)) {return false;}
            }
            if(!mismatch) {
                ok = 1;
                pruned = 0;
                return true;
            }
        }
        const size_t need_slots = (size_t)n_active + 1u;
        const size_t need_bytes = need_slots * sizeof(int);
        int *live_ids = nullptr;
        int *flags = nullptr;
        if(have_flag_pool && need_bytes <= GIZMO_TSUB_SUBSEQ_RETAIN_CAP_BYTES) {
            if(g_tsub_subseq_buf_cap < need_slots) {
                if(gizmo_gpu_let_hbm_fits(need_bytes) && gizmo_device_has_room(need_bytes, 0.5)) {
                    int *new_buf = (int *) gizmo_gpu_alloc_device(need_bytes, "tsub_subseq_buf_dev");
                    if(new_buf) {
                        if(g_tsub_subseq_buf_dev) {gizmo_gpu_free_device_unfenced(g_tsub_subseq_buf_dev);}
                        g_tsub_subseq_buf_dev = new_buf;
                        g_tsub_subseq_buf_cap = need_slots;
                    }
                }
            }
            if(g_tsub_subseq_buf_dev && g_tsub_subseq_buf_cap >= need_slots) {
                live_ids = g_tsub_subseq_buf_dev;
                flags = g_tsub_subseq_flag_dev;
            }
        }
        if(!live_ids) {
            live_tmp = Kokkos::View<int *, Device>(
                Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "tsub_live_gas"), (size_t)n_active + 2u);
            live_ids = live_tmp.data();
            flags = live_ids + n_active + 1;
        }
        Kokkos::parallel_scan("tsub_compact_live_gas", Kokkos::RangePolicy<>(exec, 0, n_active + 1),
            KOKKOS_LAMBDA(int k, int &count, bool final) {
                if(k == n_active) {
                    if(final) {live_ids[n_active] = count; *flags = 0;}
                    return;
                }
                const int i = active[k];
                if(p[i].Type == 0 && p[i].Mass > 0) {
                    if(final) {live_ids[count] = i;}
                    ++count;
                }
            });
        Kokkos::parallel_scan("tsub_match_kept_gas", Kokkos::RangePolicy<>(exec, 0, n_kept + 1),
            KOKKOS_LAMBDA(int k, int &count, bool final) {
                const int n_live = live_ids[n_active];
                if(k == n_kept) {
                    if(final) {
                        const int res = (count != n_live) ? 1 : (count != n_kept ? 2 : 0);
                        if(res) {Kokkos::atomic_or(flags, res);}
                    }
                    return;
                }
                const int i = kept[k];
                const bool gas = i >= 0 && i < num_part && p[i].Type == 0;
                if(gas && p[i].Mass <= 0) {return;}
                if(final && (!gas || count >= n_live || live_ids[count] != i)) {
                    Kokkos::atomic_or(flags, 1);
                }
                ++count;
            });
        if(have_flag_pool && flags == g_tsub_subseq_flag_dev) {
            Kokkos::deep_copy(exec,
                              Kokkos::View<int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_tsub_subseq_flag_pin),
                              Kokkos::View<const int, Device, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(flags));
            exec.fence("tsub_match_kept_gas_fence");
            if(gizmo_gpu_check_last_error("tsub_match_kept_gas", n_kept, 0)) {return false;}
            result = *g_tsub_subseq_flag_pin;
        } else {
            Kokkos::deep_copy(exec,
                              Kokkos::View<int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&result),
                              Kokkos::View<const int, Device, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(flags));
            exec.fence("tsub_match_kept_gas_fence");
            if(gizmo_gpu_check_last_error("tsub_match_kept_gas", n_kept, 0)) {return false;}
        }
        ok = (result & 1) == 0;
        pruned = ok && (result & 2);
        return true;
    } catch(const std::exception &e) {
        try { Kokkos::fence("tsub_check_resident_subseq_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_subcycle_check_resident_active_subseq: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, e.what(), __FILE__, __LINE__, __FUNCTION__);
        return false;
    } catch(...) {
        try { Kokkos::fence("tsub_check_resident_subseq_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_subcycle_check_resident_active_subseq: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_subcycle_check_resident_active_subseq: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return false;
    }
}

extern "C" int transport_subcycle_check_active_subseq_gpu(const int *act_data, int n_act_list,
                                                          const int *sym_act, int n_sym,
                                                          int *ok_out, int *pruned_out)
{
    const bool hbm_discrete = !gizmo_gpu_memory_is_host_coherent();
    if(gizmo_particle_storage_device_reads_in_place() == 0
       || gizmo_gpu_default_space_is_host() != 0
       || !((hbm_discrete && n_act_list >= 256) || gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, n_act_list))
       || n_act_list <= 0 || !act_data || !ok_out || !pruned_out) {
        return 0;
    }
    if(n_sym > 0 && !sym_act) {return 0;}
    const size_t act_b = (size_t)n_act_list * sizeof(int);
    const size_t live_b = (size_t)n_act_list * sizeof(unsigned char);
    if(!gizmo_device_has_room(act_b + live_b, 0.5)) {return 0;}
    int *d_act = (int *) gizmo_gpu_alloc_device(act_b, "tsub_subseq_act");
    if(!d_act) {return 0;}
    if(!gizmo_gpu_copy_to_device_staged(d_act, act_data, act_b)) {
        gizmo_gpu_free_device_unfenced(d_act);
        return 0;
    }
    const struct particle_data *P_d = P;
    const int num_part_k = NumPart;

    /* Fast path: exact 1-to-1 match with gizmo_sym_active_indices (pure host memcmp + GPU check). */
    const bool same_list = n_act_list == n_sym && sym_act && memcmp(act_data, sym_act, act_b) == 0;
    if(same_list) {
        int any_bad = 0;
        bool ok_fast = true;
        try {
            Kokkos::parallel_reduce("tsub_subseq_fast_check",
                Kokkos::RangePolicy<>(0, n_act_list),
                KOKKOS_LAMBDA(const int k, int &l_bad) {
                    const int ii = d_act[k];
                    if(ii < 0 || ii >= num_part_k || P_d[ii].Type != 0 || P_d[ii].Mass <= 0) {l_bad |= 1;}
                }, Kokkos::BOr<int>(any_bad));
            if(gizmo_gpu_check_last_error("tsub_subseq_fast_check", n_act_list, 0)) {ok_fast = false;}
        } catch(...) {
            ok_fast = false;
        }
        if(!ok_fast) {
            try { Kokkos::fence("tsub_subseq_fast_recover"); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "transport_subcycle_check_active_subseq_gpu: fast-check recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_gpu_free_device_unfenced(d_act);
            return 0;
        }
        if(!any_bad) {
            gizmo_gpu_free_device_unfenced(d_act);
            *ok_out = 1;
            *pruned_out = 0;
            return 1;
        }
    }

    /* Classify the live active list and the prunable kept rows together.
     * The host compares canonical indices using one compact readback. */
    const size_t sym_b = (size_t)n_sym * sizeof(int);
    const size_t flags_b = live_b + (size_t)n_sym;
    std::vector<unsigned char> flags;
    try { flags.resize(flags_b); }
    catch(const std::bad_alloc &) {
        gizmo_gpu_free_device_unfenced(d_act);
        return 0;
    }
    if(!gizmo_device_has_room(flags_b + (same_list ? 0 : sym_b), 0.5)) {
        gizmo_gpu_free_device_unfenced(d_act);
        return 0;
    }
    int *d_sym = same_list ? d_act : (sym_b > 0 ? (int *)gizmo_gpu_alloc_device(sym_b, "tsub_subseq_sym") : nullptr);
    unsigned char *d_flags = (unsigned char *)gizmo_gpu_alloc_device(flags_b, "tsub_subseq_flags");
    bool ok_gen = d_flags && (n_sym == 0 || d_sym);
    if(ok_gen && !same_list && sym_b > 0) {
        ok_gen = gizmo_gpu_copy_to_device_staged(d_sym, sym_act, sym_b);
    }
    if(ok_gen) {
        try {
            Kokkos::RangePolicy<int64_t> policy(0, (int64_t)n_act_list + n_sym);
            Kokkos::parallel_for("tsub_subseq_classify", policy, KOKKOS_LAMBDA(int64_t q) {
                const bool kept = q >= n_act_list;
                const int i = kept ? d_sym[q - n_act_list] : d_act[q];
                const bool gas = i >= 0 && i < num_part_k && P_d[i].Type == 0;
                d_flags[q] = gas && (kept ? P_d[i].Mass <= 0 : !(P_d[i].Mass <= 0));
            });
            ok_gen = gizmo_gpu_copy_from_device_staged(flags.data(), d_flags, flags_b);
        } catch(...) {
            hydro_substep_release_fence_checked("tsub_subseq_recover", "transport_subcycle_check_active_subseq_gpu");
            ok_gen = false;
        }
    }
    if(d_flags) {gizmo_gpu_free_device_unfenced(d_flags);}
    if(d_sym && d_sym != d_act) {gizmo_gpu_free_device_unfenced(d_sym);}
    gizmo_gpu_free_device_unfenced(d_act);
    if(!ok_gen) {return 0;}
    const unsigned char *h_live = flags.data(), *h_dead = flags.data() + live_b;

    int ok_v = 1, pruned_v = 0, k = 0;
    for(int idx = 0; idx < n_act_list; idx++) {
        if(!h_live[(size_t)idx]) {continue;}
        const int ii = act_data[idx];
        while(k < n_sym && sym_act[k] != ii) {
            if(!h_dead[k]) {ok_v = 0; break;}
            pruned_v = 1;
            k++;
        }
        if(!ok_v || k >= n_sym) {ok_v = 0; break;}
        k++;
    }
    while(ok_v && k < n_sym) {
        if(!h_dead[k]) {ok_v = 0; break;}
        pruned_v = 1;
        k++;
    }
    *ok_out = ok_v;
    *pruned_out = pruned_v;
    return 1;
}

extern "C" int transport_subcycle_check_ghosts_eligible_gpu(int ghost_base, int num_ghosts, int *need_prune_out)
{
    if(!need_prune_out || num_ghosts <= 0 || ghost_base < 0) {return 0;}
    const bool hbm_discrete = !gizmo_gpu_memory_is_host_coherent();
    if(gizmo_particle_storage_device_reads_in_place() == 0
       || gizmo_gpu_default_space_is_host() != 0
       || !((hbm_discrete && num_ghosts >= 256) || gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, num_ghosts))) {
        return 0;
    }
    const struct particle_data *P_d = P;
    const int ntot = NumPart;
    int any_bad = 0;
    try {
        Kokkos::parallel_reduce("tsub_check_ghost_elig", Kokkos::RangePolicy<>(0, num_ghosts),
            KOKKOS_LAMBDA(const int k, int &l_bad) {
                const int j = ghost_base + k;
                if(j < 0 || j >= ntot || P_d[j].Type != 0 || P_d[j].Mass <= 0) {l_bad |= 1;}
            }, Kokkos::BOr<int>(any_bad));
        if(gizmo_gpu_check_last_error("tsub_check_ghost_elig", num_ghosts, 0)) {return 0;}
    } catch(...) {
        try { Kokkos::fence("tsub_check_ghost_elig_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_subcycle_check_ghosts_eligible_gpu: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
    *need_prune_out = any_bad;
    return 1;
}

struct TransportPrunePrefix {
    int rows = 0;
    int64_t pairs = 0;

    KOKKOS_INLINE_FUNCTION TransportPrunePrefix &operator+=(const TransportPrunePrefix &other)
    {
        rows += other.rows;
        pairs += other.pairs;
        return *this;
    }
};

struct TransportPruneScratchPool {
    static constexpr int kRetainMaxRows = 262144;
    static constexpr int64_t kRetainMaxPairs = 4194304;
    int *row_survives = nullptr;
    int *row_dst = nullptr;
    int64_t *row_deg = nullptr;
    int64_t *pair_dst = nullptr;
    int row_cap = 0;
    int *tmp_active = nullptr;
    int64_t *tmp_offsets = nullptr;
    double *tmp_radii = nullptr;
    int tmp_row_cap = 0;
    int *tmp_neighbors = nullptr;
    int64_t tmp_pair_cap = 0;
};
static TransportPruneScratchPool g_tsub_prune_pool;

static bool tsub_prune_scratch_has_storage(void)
{
    const auto &p = g_tsub_prune_pool;
    return p.row_survives || p.row_dst || p.row_deg || p.pair_dst
        || p.tmp_active || p.tmp_offsets || p.tmp_radii || p.tmp_neighbors;
}

static void tsub_prune_scratch_free_unfenced(void)
{
    auto &p = g_tsub_prune_pool;
    if(p.row_survives) {gizmo_gpu_free_device_unfenced(p.row_survives); p.row_survives = nullptr;}
    if(p.row_dst) {gizmo_gpu_free_device_unfenced(p.row_dst); p.row_dst = nullptr;}
    if(p.row_deg) {gizmo_gpu_free_device_unfenced(p.row_deg); p.row_deg = nullptr;}
    if(p.pair_dst) {gizmo_gpu_free_device_unfenced(p.pair_dst); p.pair_dst = nullptr;}
    p.row_cap = 0;
    if(p.tmp_active) {gizmo_gpu_free_device_unfenced(p.tmp_active); p.tmp_active = nullptr;}
    if(p.tmp_offsets) {gizmo_gpu_free_device_unfenced(p.tmp_offsets); p.tmp_offsets = nullptr;}
    if(p.tmp_radii) {gizmo_gpu_free_device_unfenced(p.tmp_radii); p.tmp_radii = nullptr;}
    p.tmp_row_cap = 0;
    if(p.tmp_neighbors) {gizmo_gpu_free_device_unfenced(p.tmp_neighbors); p.tmp_neighbors = nullptr;}
    p.tmp_pair_cap = 0;
}

extern "C" int transport_subcycle_prune_csr_gpu(
    int num_part, int old_n_act, int64_t old_pairs,
    int *host_active_indices, int64_t *host_offsets, int *host_neighbors,
    gpu_neighbor_list_t *dev_csr, int *new_n_act_out, int64_t *new_pairs_out)
{
    if(new_n_act_out) {*new_n_act_out = old_n_act;}
    if(new_pairs_out) {*new_pairs_out = old_pairs;}
    if(num_part < 0 || old_n_act < 0 || old_pairs < 0 || !new_n_act_out || !new_pairs_out) {return 0;}
    if(old_n_act == 0) {
        if(host_offsets) {host_offsets[0] = 0;}
        if(dev_csr) {dev_csr->num_active = 0; dev_csr->total_pairs = 0;}
        return 1;
    }

    const bool gpu_path = dev_csr && dev_csr->neighbors && dev_csr->offsets && dev_csr->d_active
        && dev_csr->num_active == old_n_act && dev_csr->total_pairs == old_pairs
        && gizmo_gpu_is_host_backend() == 0
        && gizmo_particle_storage_device_reads_in_place() != 0;

    if(!gpu_path) {
        transport_subcycle_gpu_finish_setup();
        if(!host_offsets || (old_pairs > 0 && !host_neighbors) || (old_n_act > 0 && !host_active_indices)) {return 0;}
        int new_n = 0;
        int64_t new_pairs = 0;
        for(int aa = 0; aa < old_n_act; aa++) {
            const int i = host_active_indices[aa];
            if(i < 0 || i >= num_part || P[i].Type != 0 || !(P[i].Mass > 0)) {continue;}
            const int64_t q0 = host_offsets[aa], q1 = host_offsets[aa + 1];
            host_active_indices[new_n] = i;
            host_offsets[new_n] = new_pairs;
            for(int64_t q = q0; q < q1; q++) {
                const int j = host_neighbors[q];
                if(j >= 0 && j < num_part && P[j].Type == 0 && P[j].Mass > 0) {host_neighbors[new_pairs++] = j;}
            }
            new_n++;
        }
        host_offsets[new_n] = new_pairs;
        *new_n_act_out = new_n;
        *new_pairs_out = new_pairs;
        return 1;
    }

    int *d_row_survives = nullptr, *d_row_dst = nullptr;
    int64_t *d_row_deg = nullptr, *d_pair_dst = nullptr;
    bool row_scratch_transient = false;
    int *d_tmp_active = nullptr, *d_tmp_neighbors = nullptr;
    int64_t *d_tmp_offsets = nullptr;
    double *d_tmp_radii = nullptr;
    bool tmp_row_transient = false, tmp_pair_transient = false;
    std::vector<int> staged_neighbors;
    auto release_transient = [&]() {
        if(row_scratch_transient) {
            if(d_row_survives) {gizmo_gpu_free_device_unfenced(d_row_survives); d_row_survives = nullptr;}
            if(d_row_dst) {gizmo_gpu_free_device_unfenced(d_row_dst); d_row_dst = nullptr;}
            if(d_row_deg) {gizmo_gpu_free_device_unfenced(d_row_deg); d_row_deg = nullptr;}
            if(d_pair_dst) {gizmo_gpu_free_device_unfenced(d_pair_dst); d_pair_dst = nullptr;}
            row_scratch_transient = false;
        }
        if(tmp_row_transient) {
            if(d_tmp_active) {gizmo_gpu_free_device_unfenced(d_tmp_active); d_tmp_active = nullptr;}
            if(d_tmp_offsets) {gizmo_gpu_free_device_unfenced(d_tmp_offsets); d_tmp_offsets = nullptr;}
            if(d_tmp_radii) {gizmo_gpu_free_device_unfenced(d_tmp_radii); d_tmp_radii = nullptr;}
            tmp_row_transient = false;
        }
        if(tmp_pair_transient) {
            if(d_tmp_neighbors) {gizmo_gpu_free_device_unfenced(d_tmp_neighbors); d_tmp_neighbors = nullptr;}
            tmp_pair_transient = false;
        }
    };
    struct PruneUseGuard {
        PruneUseGuard() {++g_tsub_prune_in_use;}
        ~PruneUseGuard() {--g_tsub_prune_in_use;}
    } prune_use_guard;
    int new_n_act = 0;
    int64_t new_pairs = 0;
    bool commit_may_have_started = false;
    try {
        auto &pool = g_tsub_prune_pool;
        if(old_n_act <= TransportPruneScratchPool::kRetainMaxRows) {
            if(pool.row_cap < old_n_act) {
                if(pool.row_survives) {
                    Kokkos::fence("tsub_prune_grow_rows");
                    gizmo_gpu_free_device_unfenced(pool.row_survives); pool.row_survives = nullptr;
                    gizmo_gpu_free_device_unfenced(pool.row_dst); pool.row_dst = nullptr;
                    gizmo_gpu_free_device_unfenced(pool.row_deg); pool.row_deg = nullptr;
                    gizmo_gpu_free_device_unfenced(pool.pair_dst); pool.pair_dst = nullptr;
                    pool.row_cap = 0;
                }
                const int alloc_rows = std::min(TransportPruneScratchPool::kRetainMaxRows,
                                                std::max(old_n_act, std::max(4096, old_n_act + (old_n_act >> 2))));
                pool.row_survives = (int *)gizmo_gpu_alloc_device((size_t)alloc_rows * sizeof(int), "tsub_prune_row_keep");
                pool.row_dst = (int *)gizmo_gpu_alloc_device((size_t)alloc_rows * sizeof(int), "tsub_prune_row_dst");
                pool.row_deg = (int64_t *)gizmo_gpu_alloc_device((size_t)alloc_rows * sizeof(int64_t), "tsub_prune_row_deg");
                pool.pair_dst = (int64_t *)gizmo_gpu_alloc_device((size_t)alloc_rows * sizeof(int64_t), "tsub_prune_pair_dst");
                if(!pool.row_survives || !pool.row_dst || !pool.row_deg || !pool.pair_dst) {
                    if(pool.row_survives) {gizmo_gpu_free_device_unfenced(pool.row_survives); pool.row_survives = nullptr;}
                    if(pool.row_dst) {gizmo_gpu_free_device_unfenced(pool.row_dst); pool.row_dst = nullptr;}
                    if(pool.row_deg) {gizmo_gpu_free_device_unfenced(pool.row_deg); pool.row_deg = nullptr;}
                    if(pool.pair_dst) {gizmo_gpu_free_device_unfenced(pool.pair_dst); pool.pair_dst = nullptr;}
                    return 0;
                }
                pool.row_cap = alloc_rows;
            }
            d_row_survives = pool.row_survives;
            d_row_dst = pool.row_dst;
            d_row_deg = pool.row_deg;
            d_pair_dst = pool.pair_dst;
        } else {
            row_scratch_transient = true;
            d_row_survives = (int *)gizmo_gpu_alloc_device((size_t)old_n_act * sizeof(int), "tsub_prune_row_keep");
            d_row_dst = (int *)gizmo_gpu_alloc_device((size_t)old_n_act * sizeof(int), "tsub_prune_row_dst");
            d_row_deg = (int64_t *)gizmo_gpu_alloc_device((size_t)old_n_act * sizeof(int64_t), "tsub_prune_row_deg");
            d_pair_dst = (int64_t *)gizmo_gpu_alloc_device((size_t)old_n_act * sizeof(int64_t), "tsub_prune_pair_dst");
            if(!d_row_survives || !d_row_dst || !d_row_deg || !d_pair_dst) {
                release_transient();
                return 0;
            }
        }

        const Kokkos::DefaultExecutionSpace exec;
        const struct particle_data *P_d = P;
        int *d_active = dev_csr->d_active;
        int *d_neighbors = dev_csr->neighbors;
        int64_t *d_offsets = dev_csr->offsets;
        double *d_radii = dev_csr->d_radii;
        Kokkos::parallel_for("tsub_prune_count", Kokkos::RangePolicy<>(exec, 0, old_n_act),
            KOKKOS_LAMBDA(const int aa) {
                const int i = d_active[aa];
                const bool keep_row = i >= 0 && i < num_part && (P_d[i].Type == 0 && P_d[i].Mass > 0);
                int64_t count = 0;
                if(keep_row) {
                    for(int64_t q = d_offsets[aa]; q < d_offsets[aa + 1]; q++) {
                        const int j = d_neighbors[q];
                        if(j >= 0 && j < num_part && (P_d[j].Type == 0 && P_d[j].Mass > 0)) {count++;}
                    }
                }
                d_row_survives[aa] = keep_row ? 1 : 0;
                d_row_deg[aa] = count;
            });
        TransportPrunePrefix result{};
        Kokkos::parallel_scan("tsub_prune_scan", Kokkos::RangePolicy<>(exec, 0, old_n_act),
            KOKKOS_LAMBDA(const int aa, TransportPrunePrefix &before, const bool final_pass) {
                if(final_pass) {d_row_dst[aa] = before.rows; d_pair_dst[aa] = before.pairs;}
                before.rows += d_row_survives[aa];
                before.pairs += d_row_deg[aa];
            }, result);
        new_n_act = result.rows;
        new_pairs = result.pairs;
        if(gizmo_gpu_check_last_error("tsub_prune_scan", old_n_act)) {
            if(row_scratch_transient) {exec.fence("tsub_prune_err_free");}
            release_transient();
            return 0;
        }
        if(new_n_act == old_n_act && new_pairs == old_pairs) {
            if(row_scratch_transient) {exec.fence("tsub_prune_nochange_free"); release_transient();}
            return 1;
        }
        if(new_n_act < 0 || new_n_act > old_n_act || new_pairs < 0 || new_pairs > old_pairs
           || (dev_csr->row_capacity > 0 && new_n_act > dev_csr->row_capacity)
           || (dev_csr->pair_capacity > 0 && new_pairs > dev_csr->pair_capacity)) {
            if(row_scratch_transient) {exec.fence("tsub_prune_bounds_free"); release_transient();}
            return 0;
        }

        const int need_tmp_rows = std::max(new_n_act, 1);
        const bool need_radii = (d_radii != nullptr);
        if(need_tmp_rows <= TransportPruneScratchPool::kRetainMaxRows) {
            if(pool.tmp_row_cap < need_tmp_rows || (need_radii && !pool.tmp_radii)) {
                if(pool.tmp_active) {
                    Kokkos::fence("tsub_prune_grow_tmp_rows");
                    gizmo_gpu_free_device_unfenced(pool.tmp_active); pool.tmp_active = nullptr;
                    gizmo_gpu_free_device_unfenced(pool.tmp_offsets); pool.tmp_offsets = nullptr;
                    if(pool.tmp_radii) {gizmo_gpu_free_device_unfenced(pool.tmp_radii); pool.tmp_radii = nullptr;}
                    pool.tmp_row_cap = 0;
                }
                const int alloc_rows = std::min(TransportPruneScratchPool::kRetainMaxRows,
                                                std::max(need_tmp_rows, std::max(4096, need_tmp_rows + (need_tmp_rows >> 2))));
                pool.tmp_active = (int *)gizmo_gpu_alloc_device((size_t)alloc_rows * sizeof(int), "tsub_prune_tmp_active");
                pool.tmp_offsets = (int64_t *)gizmo_gpu_alloc_device(((size_t)alloc_rows + 1) * sizeof(int64_t), "tsub_prune_tmp_offsets");
                pool.tmp_radii = need_radii ? (double *)gizmo_gpu_alloc_device((size_t)alloc_rows * sizeof(double), "tsub_prune_tmp_radii") : nullptr;
                if(!pool.tmp_active || !pool.tmp_offsets || (need_radii && !pool.tmp_radii)) {
                    if(pool.tmp_active) {gizmo_gpu_free_device_unfenced(pool.tmp_active); pool.tmp_active = nullptr;}
                    if(pool.tmp_offsets) {gizmo_gpu_free_device_unfenced(pool.tmp_offsets); pool.tmp_offsets = nullptr;}
                    if(pool.tmp_radii) {gizmo_gpu_free_device_unfenced(pool.tmp_radii); pool.tmp_radii = nullptr;}
                    if(row_scratch_transient) {exec.fence("tsub_prune_oom_free"); release_transient();}
                    return 0;
                }
                pool.tmp_row_cap = alloc_rows;
            }
            d_tmp_active = pool.tmp_active;
            d_tmp_offsets = pool.tmp_offsets;
            d_tmp_radii = need_radii ? pool.tmp_radii : nullptr;
        } else {
            tmp_row_transient = true;
            d_tmp_active = (int *)gizmo_gpu_alloc_device((size_t)need_tmp_rows * sizeof(int), "tsub_prune_tmp_active");
            d_tmp_offsets = (int64_t *)gizmo_gpu_alloc_device(((size_t)need_tmp_rows + 1) * sizeof(int64_t), "tsub_prune_tmp_offsets");
            d_tmp_radii = need_radii ? (double *)gizmo_gpu_alloc_device((size_t)need_tmp_rows * sizeof(double), "tsub_prune_tmp_radii") : nullptr;
            if(!d_tmp_active || !d_tmp_offsets || (need_radii && !d_tmp_radii)) {
                if(row_scratch_transient) {exec.fence("tsub_prune_oom_free");}
                release_transient();
                return 0;
            }
        }

        if(new_pairs > 0) {
            if(new_pairs <= TransportPruneScratchPool::kRetainMaxPairs) {
                if(pool.tmp_pair_cap < new_pairs) {
                    if(pool.tmp_neighbors) {
                        Kokkos::fence("tsub_prune_grow_tmp_pairs");
                        gizmo_gpu_free_device_unfenced(pool.tmp_neighbors); pool.tmp_neighbors = nullptr;
                        pool.tmp_pair_cap = 0;
                    }
                    const int64_t alloc_pairs = std::min(TransportPruneScratchPool::kRetainMaxPairs,
                                                         std::max<int64_t>(new_pairs, std::max<int64_t>(65536, new_pairs + (new_pairs >> 2))));
                    pool.tmp_neighbors = (int *)gizmo_gpu_alloc_device((size_t)alloc_pairs * sizeof(int), "tsub_prune_tmp_neighbors");
                    if(!pool.tmp_neighbors) {
                        if(row_scratch_transient || tmp_row_transient) {exec.fence("tsub_prune_oom_free");}
                        release_transient();
                        return 0;
                    }
                    pool.tmp_pair_cap = alloc_pairs;
                }
                d_tmp_neighbors = pool.tmp_neighbors;
            } else {
                tmp_pair_transient = true;
                d_tmp_neighbors = (int *)gizmo_gpu_alloc_device((size_t)new_pairs * sizeof(int), "tsub_prune_tmp_neighbors");
                if(!d_tmp_neighbors) {
                    if(row_scratch_transient || tmp_row_transient) {exec.fence("tsub_prune_oom_free");}
                    release_transient();
                    return 0;
                }
            }
        }

        const int emit_new_n_act = new_n_act;
        const int64_t emit_new_pairs = new_pairs;
        Kokkos::parallel_for("tsub_prune_emit", Kokkos::RangePolicy<>(exec, 0, old_n_act),
            KOKKOS_LAMBDA(const int aa) {
                if(aa == 0) {d_tmp_offsets[emit_new_n_act] = emit_new_pairs;}
                if(!d_row_survives[aa]) {return;}
                const int dst = d_row_dst[aa];
                const int64_t pair_dst = d_pair_dst[aa];
                d_tmp_active[dst] = d_active[aa];
                d_tmp_offsets[dst] = pair_dst;
                if(d_tmp_radii) {d_tmp_radii[dst] = d_radii[aa];}
                int64_t local = 0;
                for(int64_t q = d_offsets[aa]; q < d_offsets[aa + 1]; q++) {
                    const int j = d_neighbors[q];
                    if(j >= 0 && j < num_part && (P_d[j].Type == 0 && P_d[j].Mass > 0)) {d_tmp_neighbors[pair_dst + local++] = j;}
                }
            });

        if(gizmo_gpu_check_last_error("tsub_prune_emit", old_n_act)) {
            if(row_scratch_transient || tmp_row_transient || tmp_pair_transient) {exec.fence("tsub_prune_emit_err_free");}
            release_transient();
            return 0;
        }

        if(host_neighbors && new_pairs > 0) {
            staged_neighbors.resize((size_t)new_pairs);
            if(!gizmo_gpu_copy_from_device_staged(staged_neighbors.data(), d_tmp_neighbors, (size_t)new_pairs * sizeof(int))) {
                if(row_scratch_transient || tmp_row_transient || tmp_pair_transient) {exec.fence("tsub_prune_copy_fail");}
                release_transient();
                return 0;
            }
        }

        /* Once either in-place commit kernel is queued, dev_csr buffers may be partially
         * overwritten: any failure from here onward must invalidate dev_csr and request a
         * collective controlled stop so the caller never falls back to host pruning over
         * mutated device arrays. */
        commit_may_have_started = true;
        Kokkos::parallel_for("tsub_prune_commit_rows", Kokkos::RangePolicy<>(exec, 0, emit_new_n_act + 1),
            KOKKOS_LAMBDA(const int r) {
                d_offsets[r] = d_tmp_offsets[r];
                if(r < emit_new_n_act) {
                    d_active[r] = d_tmp_active[r];
                    if(d_radii) {d_radii[r] = d_tmp_radii[r];}
                }
            });
        if(emit_new_pairs > 0) {
            Kokkos::parallel_for("tsub_prune_commit_pairs",
                Kokkos::RangePolicy<Kokkos::IndexType<int64_t>>(exec, 0, emit_new_pairs),
                KOKKOS_LAMBDA(const int64_t q) {
                    d_neighbors[q] = d_tmp_neighbors[q];
                });
        }
        exec.fence("tsub_prune_commit");
        if(gizmo_gpu_check_last_error("tsub_prune_commit", old_n_act)) {
            dev_csr->num_active = -1;
            dev_csr->total_pairs = -1;
            if(!gizmo_controlled_stop_local_reason()) {
                gizmo_request_controlled_stop(90009003, "transport CSR in-place commit failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            release_transient();
            return 0;
        }
    } catch(...) {
        try {Kokkos::fence("tsub_prune_recover");}
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "transport CSR prune recovery fence failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        if(commit_may_have_started) {
            dev_csr->num_active = -1;
            dev_csr->total_pairs = -1;
            if(!gizmo_controlled_stop_local_reason()) {
                gizmo_request_controlled_stop(90009003, "transport CSR in-place commit threw exception",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
        }
        release_transient();
        return 0;
    }

    /* All device work and any host copy have completed. Publish counts and host
     * mirrors before releasing any above-cap transient scratch. */
    dev_csr->num_active = new_n_act;
    dev_csr->total_pairs = new_pairs;
    if(host_active_indices && new_n_act > 0) {
        memcpy(host_active_indices, dev_csr->d_active, (size_t)new_n_act * sizeof(int));
    }
    if(host_offsets && host_offsets != dev_csr->offsets) {
        memcpy(host_offsets, dev_csr->offsets, ((size_t)new_n_act + 1) * sizeof(int64_t));
    }
    if(!staged_neighbors.empty()) {
        memcpy(host_neighbors, staged_neighbors.data(), staged_neighbors.size() * sizeof(int));
    }
    *new_n_act_out = new_n_act;
    *new_pairs_out = new_pairs;
    release_transient();
    return 1;
}

/* Launch-only runtime error check for unfenced stream-ordered kernels:
 * avoids touching the __managed__ device sentinel while kernels are in flight
 * (safe on CUDA concurrentManagedAccess == 0). */
static inline int tsub_check_launch_error_unfenced(const char *tag, int n)
{
#if defined(__CUDACC__)
    cudaError_t err = cudaGetLastError();
    if(err != cudaSuccess) {
        char reason[256];
        snprintf(reason, sizeof(reason), "%s: CUDA launch error (N=%d): %s", tag, n, cudaGetErrorString(err));
        gizmo_request_controlled_stop(90009001, reason, __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
#elif defined(__HIPCC__)
    hipError_t err = hipGetLastError();
    if(err != hipSuccess) {
        char reason[256];
        snprintf(reason, sizeof(reason), "%s: HIP launch error (N=%d): %s", tag, n, hipGetErrorString(err));
        gizmo_request_controlled_stop(90009001, reason, __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
#else
    (void)tag; (void)n;
#endif
    return 0;
}

static int transport_subcycle_pack_finish_deferred(int /*n*/)
{
    transport_substep_async_note_fenced();
    return transport_subcycle_note_deferred_pack_fenced() ? 0 : 1;
}

int transport_substep_check_launch_error_unfenced(const char *tag, int n)
{
    return tsub_check_launch_error_unfenced(tag, n);
}

/* Exception-safe particle_arena DevicePhase guard for transport unpack kernels:
 * cancels ownership without advancing pub_serial if an exception occurs before
 * parallel_for submission, and commits via device_end once submitted (including
 * after recovery from a partial launch failure). */
struct TsubUnpackDevicePhaseGuard {
    particle_arena::DevicePhase phase{};
    bool submitted = false;
    TsubUnpackDevicePhaseGuard(particle_arena::FieldMask reads, particle_arena::FieldMask writes, const char *site)
        : phase(particle_arena::device_begin(reads, writes, site)) {}
    ~TsubUnpackDevicePhaseGuard() noexcept {
        try {
            if(submitted) {particle_arena::device_end(phase);}
            else {particle_arena::device_cancel(phase);}
        } catch(...) {
            gizmo_request_controlled_stop(90009001, "TsubUnpackDevicePhaseGuard: arena phase close failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
    }
};

#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE
int transport_restore_tier1_pack_device(const int *d_slots, char *d_buf, int n, size_t rb)
{
    if(rb != sizeof(struct transport_restore_tier1_payload)
       || gizmo_particle_storage_is_device_resident() == 0) {
        return 0;
    }
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    const struct particle_data *P_d = P;
    const struct gas_cell_data *C_d = CellP;
    const int ngas = N_gas;
    const int ntot = NumPart;
    auto *dst_arr = reinterpret_cast<struct transport_restore_tier1_payload *>(d_buf);
    try {
        Kokkos::DefaultExecutionSpace exec;
        Kokkos::parallel_for("tsub_restore_t1_pack_dev", Kokkos::RangePolicy<>(exec, 0, n),
            KOKKOS_LAMBDA(const int k) {
                const int s = d_slots[k];
                if(s < 0 || s >= ntot) {memset(&dst_arr[k], 0, sizeof(dst_arr[k])); return;}
                transport_restore_tier1_pack_one(P_d, C_d, ngas, s, dst_arr[k]);
            });
        if(ghost_pack_fence_deferred()) {
            if(tsub_check_launch_error_unfenced("tsub_restore_t1_pack_dev", n)) {return -1;}
            ghost_pack_note_deferred_launch(transport_subcycle_pack_finish_deferred, n);
        } else {
            exec.fence("tsub_restore_t1_pack_dev_fence");
            ghost_plan_device_recv_fenced();
            if(gizmo_gpu_check_last_error("tsub_restore_t1_pack_dev", n, 0)) {return -1;}
        }
    } catch(...) {
        try { Kokkos::fence("tsub_restore_t1_pack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_restore_tier1_pack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_restore_tier1_pack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}

int transport_restore_tier1_unpack_device(const int *d_slots, const char *d_buf, int n, size_t rb,
                                          const int *h_slots, int class_id)
{
    if(rb != sizeof(struct transport_restore_tier1_payload)
       || gizmo_particle_storage_is_device_resident() == 0) {
        return 0;
    }
    if(n == -2) {return 1;}
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    TsubUnpackDevicePhaseGuard arena_phase(0, transport_restore_tier1_write_mask(), "tsub_restore_t1_unpack_dev");
    struct particle_data *P_d = arena_phase.phase.p;
    struct gas_cell_data *C_d = arena_phase.phase.cell;
    const int ntot = NumPart;
    const integertime ti_cur = All.Ti_Current;
    const auto *src_arr = reinterpret_cast<const struct transport_restore_tier1_payload *>(d_buf);
    try {
        const Kokkos::DefaultExecutionSpace exec;
        arena_phase.submitted = true;
        Kokkos::parallel_for("tsub_restore_t1_unpack_dev", Kokkos::RangePolicy<>(exec, 0, n),
            KOKKOS_LAMBDA(const int k) {
                const int s = d_slots[k];
                if(s < 0 || s >= ntot) {return;}
                transport_restore_tier1_unpack_one(P_d, C_d, ti_cur, s, src_arr[k]);
            });
        /* Corridor plan receives (class_id >= 0) stay stream-ordered on the default execution
         * space and register explicit completion; legacy unfiltered receives drain inline. */
        if(class_id >= 0) {
            g_transport_setup_pending = true;
            if(tsub_check_launch_error_unfenced("tsub_restore_t1_unpack_dev", n)) {return 1;}
        } else if(h_slots) {
            exec.fence("tsub_restore_t1_unpack_dev_fence");
            if(gizmo_gpu_check_last_error("tsub_restore_t1_unpack_dev", n, 0)) {return 1;}
        } else {
            if(tsub_check_launch_error_unfenced("tsub_restore_t1_unpack_dev", n)) {return 1;}
        }
    } catch(...) {
        try { Kokkos::fence("tsub_restore_t1_unpack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_restore_tier1_unpack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_restore_tier1_unpack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    return 1;
}

int transport_restore_tier2_pack_device(const int *d_slots, char *d_buf, int n, size_t rb)
{
    if(rb != sizeof(struct transport_restore_tier2_payload)
       || gizmo_particle_storage_is_device_resident() == 0) {
        return 0;
    }
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    const struct particle_data *P_d = P;
    const struct gas_cell_data *C_d = CellP;
    const int ngas = N_gas;
    const int ntot = NumPart;
    auto *dst_arr = reinterpret_cast<struct transport_restore_tier2_payload *>(d_buf);
    try {
        Kokkos::DefaultExecutionSpace exec;
        Kokkos::parallel_for("tsub_restore_t2_pack_dev", Kokkos::RangePolicy<>(exec, 0, n),
            KOKKOS_LAMBDA(const int k) {
                const int s = d_slots[k];
                if(s < 0 || s >= ntot) {memset(&dst_arr[k], 0, sizeof(dst_arr[k])); return;}
                transport_restore_tier2_pack_one(P_d, C_d, ngas, s, dst_arr[k]);
            });
        if(ghost_pack_fence_deferred()) {
            if(tsub_check_launch_error_unfenced("tsub_restore_t2_pack_dev", n)) {return -1;}
            ghost_pack_note_deferred_launch(transport_subcycle_pack_finish_deferred, n);
        } else {
            exec.fence("tsub_restore_t2_pack_dev_fence");
            g_transport_setup_pending = false;
            ghost_plan_device_recv_fenced();
            if(gizmo_gpu_check_last_error("tsub_restore_t2_pack_dev", n, 0)) {return -1;}
        }
    } catch(...) {
        try { Kokkos::fence("tsub_restore_t2_pack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_restore_tier2_pack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_restore_tier2_pack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}

int transport_restore_tier2_unpack_device(const int *d_slots, const char *d_buf, int n, size_t rb,
                                          const int *h_slots, int class_id)
{
    if(rb != sizeof(struct transport_restore_tier2_payload)
       || gizmo_particle_storage_is_device_resident() == 0) {
        return 0;
    }
    if(n == -2) {transport_subcycle_gpu_finish_setup(); return 1;}
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    TsubUnpackDevicePhaseGuard arena_phase(0, transport_restore_tier2_write_mask(), "tsub_restore_t2_unpack_dev");
    struct particle_data *P_d = arena_phase.phase.p;
    struct gas_cell_data *C_d = arena_phase.phase.cell;
    const int ntot = NumPart;
    const auto *src_arr = reinterpret_cast<const struct transport_restore_tier2_payload *>(d_buf);
    try {
        arena_phase.submitted = true;
        Kokkos::parallel_for("tsub_restore_t2_unpack_dev", Kokkos::RangePolicy<>(0, n),
            KOKKOS_LAMBDA(const int k) {
                const int s = d_slots[k];
                if(s < 0 || s >= ntot) {return;}
                transport_restore_tier2_unpack_one(P_d, C_d, s, src_arr[k]);
            });
        /* Corridor receives (class_id >= 0) drain with the next setup consumer independent of h_slots. */
        if(class_id >= 0 || h_slots) {g_transport_setup_pending = true;}
        if(tsub_check_launch_error_unfenced("tsub_restore_t2_unpack_dev", n)) {return 1;}
    } catch(...) {
        try { Kokkos::fence("tsub_restore_t2_unpack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_restore_tier2_unpack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        g_transport_setup_pending = false;
        gizmo_request_controlled_stop(90009001, "transport_restore_tier2_unpack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    return 1;
}
#endif /* TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE */

#ifdef TRANSPORT_SUBCYCLE
template <class TeamMember>
static KOKKOS_INLINE_FUNCTION void tsub_team_copy_bytes(const TeamMember &team, void *dst_v, const void *src_v, size_t nbytes)
{
    auto *dst = reinterpret_cast<unsigned char *>(dst_v);
    const auto *src = reinterpret_cast<const unsigned char *>(src_v);
    const size_t nwords = nbytes / sizeof(uint32_t);
    if(((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3u) == 0u) {
#if defined(__GNUC__) || defined(__clang__)
        auto *da = reinterpret_cast<unsigned char *>(__builtin_assume_aligned(dst, 4));
        const auto *sa = reinterpret_cast<const unsigned char *>(__builtin_assume_aligned(src, 4));
#else
        auto *da = dst;
        const auto *sa = src;
#endif
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nwords), [&](const size_t w) {
            uint32_t val;
            memcpy(&val, sa + w * sizeof(uint32_t), sizeof(uint32_t));
            memcpy(da + w * sizeof(uint32_t), &val, sizeof(uint32_t));
        });
    } else {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nwords), [&](const size_t w) {
            uint32_t val;
            memcpy(&val, src + w * sizeof(uint32_t), sizeof(uint32_t));
            memcpy(dst + w * sizeof(uint32_t), &val, sizeof(uint32_t));
        });
    }
    const size_t rem = nbytes - nwords * sizeof(uint32_t);
    if(rem > 0) {
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            memcpy(dst + nwords * sizeof(uint32_t), src + nwords * sizeof(uint32_t), rem);
        });
    }
}

template <class TeamMember>
static KOKKOS_INLINE_FUNCTION void tsub_team_zero_bytes(const TeamMember &team, void *dst_v, size_t nbytes)
{
    auto *dst = reinterpret_cast<unsigned char *>(dst_v);
    const size_t nwords = nbytes / sizeof(uint32_t);
    if((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) {
#if defined(__GNUC__) || defined(__clang__)
        auto *da = reinterpret_cast<unsigned char *>(__builtin_assume_aligned(dst, 4));
#else
        auto *da = dst;
#endif
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nwords), [&](const size_t w) {
            const uint32_t z = 0;
            memcpy(da + w * sizeof(uint32_t), &z, sizeof(uint32_t));
        });
    } else {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nwords), [&](const size_t w) {
            const uint32_t z = 0;
            memcpy(dst + w * sizeof(uint32_t), &z, sizeof(uint32_t));
        });
    }
    const size_t rem = nbytes - nwords * sizeof(uint32_t);
    if(rem > 0) {
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            memset(dst + nwords * sizeof(uint32_t), 0, rem);
        });
    }
}
#endif /* TRANSPORT_SUBCYCLE */

#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_FULL

int transport_restore_full_pack_device(const int *d_slots, char *d_buf, int n, size_t rb)
{
    if(rb != sizeof(struct transport_restore_full_payload)
       || gizmo_particle_storage_is_device_resident() == 0) {
        return 0;
    }
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    const struct particle_data *P_d = P;
    const struct gas_cell_data *C_d = CellP;
    const int ngas = N_gas;
    const int ntot = NumPart;
    auto *dst_arr = reinterpret_cast<struct transport_restore_full_payload *>(d_buf);
    try {
        using Exec = Kokkos::DefaultExecutionSpace;
        const Exec exec;
#if defined(KOKKOS_ENABLE_HIP)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 64);
#elif defined(KOKKOS_ENABLE_CUDA)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 128);
#else
        const Kokkos::TeamPolicy<Exec> policy(exec, n, Kokkos::AUTO);
#endif
        Kokkos::parallel_for("tsub_restore_full_pack_dev", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const int k = team.league_rank();
                const int s = d_slots[k];
                auto &dst = dst_arr[k];
                if(s < 0 || s >= ntot) {
                    tsub_team_zero_bytes(team, &dst, sizeof(dst));
                    return;
                }
                const struct particle_data &p = P_d[s];
                const bool is_gas = (p.Type == 0 && s < ngas);
                /* Zero whole record cooperatively for deterministic wire padding (parity with host). */
                tsub_team_zero_bytes(team, &dst, sizeof(dst));
                team.team_barrier();
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    dst.Type         = p.Type;
                    dst.Mass         = p.Mass;
                    dst.TimeBin      = p.TimeBin;
                    dst.Pos          = p.Pos;
                    dst.KernelRadius = p.KernelRadius;
                    dst.dt_step      = p.dt_step;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
                    dst.TimestepDilationFactor = p.TimestepDilationFactor;
#endif
#ifdef HYDRO_MESHLESS_FINITE_MASS
                    dst.DrkernNgbFactor = p.DrkernNgbFactor;
#endif
#if defined(SINK_WIND_SPAWN) || defined(BOX_BND_PARTICLES)
                    dst.ID = p.ID;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
                    dst.AGS_zeta = p.AGS_zeta;
#endif
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
                    dst.GradRho = p.GradRho;
#endif
#ifdef HYDRO_MULTIFLUID
                    dst.FluidType = p.FluidType;
#endif
                    if(is_gas) {
                        const struct gas_cell_data &c = C_d[s];
                        dst.Density             = c.Density;
                        dst.Pressure            = c.Pressure;
                        dst.VelPred             = c.VelPred;
                        dst.NV_T                = c.NV_T;
                        dst.ConditionNumber     = c.ConditionNumber;
                        dst.MaxSignalVel        = c.MaxSignalVel;
#if !defined(HYDRO_KERNEL_SURFACE_VOLCORR)
                        dst.FaceClosureError    = c.FaceClosureError;
#endif
                        dst.InternalEnergyPred  = c.InternalEnergyPred;
                        dst.Temperature         = c.Temperature;
                        dst.Gamma               = c.Gamma;
                        dst.MeanMolecularWeight = c.MeanMolecularWeight;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
                        dst.u_anchor = c.u_anchor;
#endif
#ifdef EOS_GENERAL
                        dst.SoundSpeed = c.SoundSpeed;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
                        dst.MolecularMassFraction = c.MolecularMassFraction;
                        dst.Ne                    = c.Ne;
#endif
#if defined(MAGNETIC) || defined(COSMIC_RAY_FLUID)
                        dst.CellMass = c.Mass;
#endif
#ifdef MAGNETIC
                        dst.BPred = c.BPred;
#ifdef DIVBCLEANING_DEDNER
                        dst.PhiPred = c.PhiPred;
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
                        dst.FlagForConstrainedGradients = c.FlagForConstrainedGradients;
                        dst.Face_Area                   = c.Face_Area;
#endif
#endif
#ifdef MHD_MODIFIED_GRADIENT
                        dst.MG_cgcoeff     = c.MG_cgcoeff;
                        dst.MG_piece_token = c.MG_piece_token;
                        dst.MG_envelope    = c.MG_envelope;
#endif
#ifdef MHD_NON_IDEAL
                        dst.Eta_MHD_OhmicResistivity_Coeff   = c.Eta_MHD_OhmicResistivity_Coeff;
                        dst.Eta_MHD_HallEffect_Coeff         = c.Eta_MHD_HallEffect_Coeff;
                        dst.Eta_MHD_AmbiPolarDiffusion_Coeff = c.Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
                        dst.NonIdealMHDFluxPred = c.NonIdealMHDFluxPred;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
                        dst.Radiation_Temperature = c.Radiation_Temperature;
                        dst.Dust_Temperature      = c.Dust_Temperature;
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
                        dst.Rad_Flux_UV  = c.Rad_Flux_UV;
                        dst.Rad_Flux_EUV = c.Rad_Flux_EUV;
#endif
#ifdef GALSF_SUBGRID_WINDS
                        dst.DelayTime = c.DelayTime;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
                        dst.n_e_cell = c.n_e_cell;
                        dst.T_e_cell = c.T_e_cell;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
                        dst.E_battery_T2_cell = c.E_battery_T2_cell;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                        dst.Transport_Dt_Subcycle = c.Transport_Dt_Subcycle;
#endif
                    }
                });
#ifdef TURB_DIFF_METALS
                tsub_team_copy_bytes(team, dst.Metallicity, p.Metallicity, sizeof(dst.Metallicity));
#endif
                if(is_gas) {
                    const struct gas_cell_data &c = C_d[s];
                    tsub_team_copy_bytes(team, &dst.Gradients, &c.Gradients, sizeof(dst.Gradients));
#ifdef COSMIC_RAY_FLUID
                    tsub_team_copy_bytes(team, dst.CosmicRayEnergy, c.CosmicRayEnergy, sizeof(dst.CosmicRayEnergy));
                    tsub_team_copy_bytes(team, dst.CosmicRayEnergyPred, c.CosmicRayEnergyPred, sizeof(dst.CosmicRayEnergyPred));
                    tsub_team_copy_bytes(team, dst.CosmicRayDiffusionCoeff, c.CosmicRayDiffusionCoeff, sizeof(dst.CosmicRayDiffusionCoeff));
                    tsub_team_copy_bytes(team, dst.CosmicRayFluxPred, c.CosmicRayFluxPred, sizeof(dst.CosmicRayFluxPred));
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                    tsub_team_copy_bytes(team, dst.CosmicRayAlfvenEnergyPred, c.CosmicRayAlfvenEnergyPred, sizeof(dst.CosmicRayAlfvenEnergyPred));
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
                    tsub_team_copy_bytes(team, dst.CosmicRay_Number_in_Bin, c.CosmicRay_Number_in_Bin, sizeof(dst.CosmicRay_Number_in_Bin));
                    tsub_team_copy_bytes(team, dst.Flux_Number_to_Energy_Correction_Factor, c.Flux_Number_to_Energy_Correction_Factor,
                                         sizeof(dst.Flux_Number_to_Energy_Correction_Factor));
#endif
#endif
#if defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0))
                    tsub_team_copy_bytes(team, dst.Rad_E_gamma_Pred, c.Rad_E_gamma_Pred, sizeof(dst.Rad_E_gamma_Pred));
#endif
#if (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_COMPGRAD_ET_IN_NGB_LOOP)) || \
    (defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR))
                    tsub_team_copy_bytes(team, dst.ET, c.ET, sizeof(dst.ET));
#endif
#if defined(RT_EVOLVE_FLUX) && (defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_M1_SECONDORDER)))
                    tsub_team_copy_bytes(team, dst.Rad_Flux_Pred, c.Rad_Flux_Pred, sizeof(dst.Rad_Flux_Pred));
#endif
#ifdef RT_SOLVER_EXPLICIT
                    tsub_team_copy_bytes(team, dst.Rad_Kappa, c.Rad_Kappa, sizeof(dst.Rad_Kappa));
#endif
#if defined(RT_FLUXLIMITER) && (defined(RT_SOLVER_EXPLICIT) || defined(RT_COMPGRAD_EDDINGTON_TENSOR))
                    tsub_team_copy_bytes(team, dst.Rad_Flux_Limiter, c.Rad_Flux_Limiter, sizeof(dst.Rad_Flux_Limiter));
#endif
                }
            });
        if(ghost_pack_fence_deferred()) {
            if(tsub_check_launch_error_unfenced("tsub_restore_full_pack_dev", n)) {return -1;}
            ghost_pack_note_deferred_launch(transport_subcycle_pack_finish_deferred, n);
        } else {
            exec.fence("tsub_restore_full_pack_dev_fence");
            ghost_plan_device_recv_fenced();
            if(gizmo_gpu_check_last_error("tsub_restore_full_pack_dev", n, 0)) {return -1;}
        }
    } catch(...) {
        try { Kokkos::fence("tsub_restore_full_pack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_restore_full_pack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_restore_full_pack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}

int transport_restore_full_unpack_device(const int *d_slots, const char *d_buf, int n, size_t rb,
                                         const int *h_slots, int class_id)
{
    if(rb != sizeof(struct transport_restore_full_payload)
       || gizmo_particle_storage_is_device_resident() == 0) {
        return 0;
    }
    if(n == -2) {return 1;}
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    TsubUnpackDevicePhaseGuard arena_phase(0, transport_restore_full_write_mask(), "tsub_restore_full_unpack_dev");
    struct particle_data *P_d = arena_phase.phase.p;
    struct gas_cell_data *C_d = arena_phase.phase.cell;
    const int ntot = NumPart;
    const int max_gas = All.MaxPartGas;
    const integertime ti_cur = All.Ti_Current;
    const auto *src_arr = reinterpret_cast<const struct transport_restore_full_payload *>(d_buf);
    try {
        using Exec = Kokkos::DefaultExecutionSpace;
        const Exec exec;
#if defined(KOKKOS_ENABLE_HIP)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 64);
#elif defined(KOKKOS_ENABLE_CUDA)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 128);
#else
        const Kokkos::TeamPolicy<Exec> policy(exec, n, Kokkos::AUTO);
#endif
        arena_phase.submitted = true;
        Kokkos::parallel_for("tsub_restore_full_unpack_dev", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const int k = team.league_rank();
                const int s = d_slots[k];
                if(s < 0 || s >= ntot) {return;}
                const auto &src = src_arr[k];
                struct particle_data &p = P_d[s];
                const bool is_gas = (src.Type == 0 && s < max_gas);
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    p.Type         = src.Type;
                    p.Mass         = src.Mass;
                    p.TimeBin      = src.TimeBin;
                    p.Pos          = src.Pos;
                    p.KernelRadius = src.KernelRadius;
                    p.dt_step      = src.dt_step;
                    p.Ti_current   = ti_cur;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
                    p.TimestepDilationFactor = src.TimestepDilationFactor;
#endif
#ifdef HYDRO_MESHLESS_FINITE_MASS
                    p.DrkernNgbFactor = src.DrkernNgbFactor;
#endif
#if defined(SINK_WIND_SPAWN) || defined(BOX_BND_PARTICLES)
                    p.ID = src.ID;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
                    p.AGS_zeta = src.AGS_zeta;
#endif
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
                    p.GradRho = src.GradRho;
#endif
#ifdef HYDRO_MULTIFLUID
                    p.FluidType = src.FluidType;
#endif
                    if(is_gas) {
                        struct gas_cell_data &c = C_d[s];
                        c.Density             = src.Density;
                        c.Pressure            = src.Pressure;
                        c.VelPred             = src.VelPred;
                        c.NV_T                = src.NV_T;
                        c.ConditionNumber     = src.ConditionNumber;
                        c.MaxSignalVel        = src.MaxSignalVel;
#if !defined(HYDRO_KERNEL_SURFACE_VOLCORR)
                        c.FaceClosureError    = src.FaceClosureError;
#endif
                        c.InternalEnergyPred  = src.InternalEnergyPred;
                        c.Temperature         = src.Temperature;
                        c.Gamma               = src.Gamma;
                        c.MeanMolecularWeight = src.MeanMolecularWeight;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
                        c.u_anchor = src.u_anchor;
#endif
#ifdef EOS_GENERAL
                        c.SoundSpeed = src.SoundSpeed;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
                        c.MolecularMassFraction = src.MolecularMassFraction;
                        c.Ne                    = src.Ne;
#endif
#if defined(MAGNETIC) || defined(COSMIC_RAY_FLUID)
                        c.Mass = src.CellMass;
#endif
#ifdef MAGNETIC
                        c.BPred = src.BPred;
#ifdef DIVBCLEANING_DEDNER
                        c.PhiPred = src.PhiPred;
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
                        c.FlagForConstrainedGradients = src.FlagForConstrainedGradients;
                        c.Face_Area                   = src.Face_Area;
#endif
#endif
#ifdef MHD_MODIFIED_GRADIENT
                        c.MG_cgcoeff     = src.MG_cgcoeff;
                        c.MG_piece_token = src.MG_piece_token;
                        c.MG_envelope    = src.MG_envelope;
#endif
#ifdef MHD_NON_IDEAL
                        c.Eta_MHD_OhmicResistivity_Coeff   = src.Eta_MHD_OhmicResistivity_Coeff;
                        c.Eta_MHD_HallEffect_Coeff         = src.Eta_MHD_HallEffect_Coeff;
                        c.Eta_MHD_AmbiPolarDiffusion_Coeff = src.Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
                        c.NonIdealMHDFluxPred = src.NonIdealMHDFluxPred;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
                        c.Radiation_Temperature = src.Radiation_Temperature;
                        c.Dust_Temperature      = src.Dust_Temperature;
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
                        c.Rad_Flux_UV  = src.Rad_Flux_UV;
                        c.Rad_Flux_EUV = src.Rad_Flux_EUV;
#endif
#ifdef GALSF_SUBGRID_WINDS
                        c.DelayTime = src.DelayTime;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
                        c.n_e_cell = src.n_e_cell;
                        c.T_e_cell = src.T_e_cell;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
                        c.E_battery_T2_cell = src.E_battery_T2_cell;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                        c.Transport_Dt_Subcycle = src.Transport_Dt_Subcycle;
#endif
                    }
                });
#ifdef TURB_DIFF_METALS
                tsub_team_copy_bytes(team, p.Metallicity, src.Metallicity, sizeof(p.Metallicity));
#endif
                if(is_gas) {
                    struct gas_cell_data &c = C_d[s];
                    tsub_team_copy_bytes(team, &c.Gradients, &src.Gradients, sizeof(c.Gradients));
#ifdef COSMIC_RAY_FLUID
                    tsub_team_copy_bytes(team, c.CosmicRayEnergy, src.CosmicRayEnergy, sizeof(c.CosmicRayEnergy));
                    tsub_team_copy_bytes(team, c.CosmicRayEnergyPred, src.CosmicRayEnergyPred, sizeof(c.CosmicRayEnergyPred));
                    tsub_team_copy_bytes(team, c.CosmicRayDiffusionCoeff, src.CosmicRayDiffusionCoeff, sizeof(c.CosmicRayDiffusionCoeff));
                    tsub_team_copy_bytes(team, c.CosmicRayFluxPred, src.CosmicRayFluxPred, sizeof(c.CosmicRayFluxPred));
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                    tsub_team_copy_bytes(team, c.CosmicRayAlfvenEnergyPred, src.CosmicRayAlfvenEnergyPred, sizeof(c.CosmicRayAlfvenEnergyPred));
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
                    tsub_team_copy_bytes(team, c.CosmicRay_Number_in_Bin, src.CosmicRay_Number_in_Bin, sizeof(c.CosmicRay_Number_in_Bin));
                    tsub_team_copy_bytes(team, c.Flux_Number_to_Energy_Correction_Factor, src.Flux_Number_to_Energy_Correction_Factor,
                                         sizeof(c.Flux_Number_to_Energy_Correction_Factor));
#endif
#endif
#if defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0))
                    tsub_team_copy_bytes(team, c.Rad_E_gamma_Pred, src.Rad_E_gamma_Pred, sizeof(c.Rad_E_gamma_Pred));
#endif
#if (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_COMPGRAD_ET_IN_NGB_LOOP)) || \
    (defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR))
                    tsub_team_copy_bytes(team, c.ET, src.ET, sizeof(c.ET));
#endif
#if defined(RT_EVOLVE_FLUX) && (defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_M1_SECONDORDER)))
                    tsub_team_copy_bytes(team, c.Rad_Flux_Pred, src.Rad_Flux_Pred, sizeof(c.Rad_Flux_Pred));
#endif
#ifdef RT_SOLVER_EXPLICIT
                    tsub_team_copy_bytes(team, c.Rad_Kappa, src.Rad_Kappa, sizeof(c.Rad_Kappa));
#endif
#if defined(RT_FLUXLIMITER) && (defined(RT_SOLVER_EXPLICIT) || defined(RT_COMPGRAD_EDDINGTON_TENSOR))
                    tsub_team_copy_bytes(team, c.Rad_Flux_Limiter, src.Rad_Flux_Limiter, sizeof(c.Rad_Flux_Limiter));
#endif
                }
            });
        if(class_id >= 0) {
            g_transport_setup_pending = true;
            if(tsub_check_launch_error_unfenced("tsub_restore_full_unpack_dev", n)) {return -1;}
        } else if(h_slots) {
            exec.fence("tsub_restore_full_unpack_dev_fence");
            if(gizmo_gpu_check_last_error("tsub_restore_full_unpack_dev", n, 0)) {return -1;}
        } else {
            if(tsub_check_launch_error_unfenced("tsub_restore_full_unpack_dev", n)) {return -1;}
        }
    } catch(...) {
        try { Kokkos::fence("tsub_restore_full_unpack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_restore_full_unpack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_restore_full_unpack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}
#endif /* TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_FULL */

#ifdef TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_DELTA

template <typename TeamMember>
struct TsubRestoreDeltaTeamPolicy {
    const TeamMember &team;
    template <typename Fn>
    KOKKOS_INLINE_FUNCTION void single(Fn &&fn) const {
        Kokkos::single(Kokkos::PerTeam(team), fn);
    }
    KOKKOS_INLINE_FUNCTION void copy_bytes(void *dst, const void *src, size_t n) const {
        tsub_team_copy_bytes(team, dst, src, n);
    }
};

int transport_restore_delta_pack_device(const int *d_slots, char *d_buf, int n, size_t rb)
{
    if(rb != sizeof(struct transport_restore_delta_payload)
       || gizmo_particle_storage_is_device_resident() == 0) {
        return 0;
    }
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    if((reinterpret_cast<uintptr_t>(d_buf) % alignof(struct transport_restore_delta_payload)) != 0u) {return 0;}
    const struct particle_data *P_d = P;
    const struct gas_cell_data *C_d = CellP;
    const int ngas = N_gas;
    const int ntot = NumPart;
    auto *dst_arr = reinterpret_cast<struct transport_restore_delta_payload *>(d_buf);
    try {
        using Exec = Kokkos::DefaultExecutionSpace;
        const Exec exec;
#if defined(KOKKOS_ENABLE_HIP)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 64);
#elif defined(KOKKOS_ENABLE_CUDA)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 128);
#else
        const Kokkos::TeamPolicy<Exec> policy(exec, n, Kokkos::AUTO);
#endif
        Kokkos::parallel_for("tsub_restore_delta_pack_dev", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const int k = team.league_rank();
                const int s = d_slots[k];
                auto &dst = dst_arr[k];
                tsub_team_zero_bytes(team, &dst, sizeof(dst));
                if(s < 0 || s >= ntot) {return;}
                team.team_barrier();
                const struct particle_data &p = P_d[s];
                const bool is_gas = (p.Type == 0 && s < ngas);
                transport_restore_delta_pack_with_policy(
                    p, is_gas ? &C_d[s] : nullptr, is_gas, dst,
                    TsubRestoreDeltaTeamPolicy<Kokkos::TeamPolicy<Exec>::member_type>{team});
            });
        if(ghost_pack_fence_deferred()) {
            if(tsub_check_launch_error_unfenced("tsub_restore_delta_pack_dev", n)) {return -1;}
            ghost_pack_note_deferred_launch(transport_subcycle_pack_finish_deferred, n);
        } else {
            exec.fence("tsub_restore_delta_pack_dev_fence");
            ghost_plan_device_recv_fenced();
            if(gizmo_gpu_check_last_error("tsub_restore_delta_pack_dev", n, 0)) {return -1;}
        }
    } catch(...) {
        try { Kokkos::fence("tsub_restore_delta_pack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_restore_delta_pack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_restore_delta_pack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}

int transport_restore_delta_unpack_device(const int *d_slots, const char *d_buf, int n, size_t rb,
                                          const int *h_slots, int class_id)
{
    if(rb != sizeof(struct transport_restore_delta_payload)
       || gizmo_particle_storage_is_device_resident() == 0) {
        return 0;
    }
    if(n == -2) {return 1;}
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    if((reinterpret_cast<uintptr_t>(d_buf) % alignof(struct transport_restore_delta_payload)) != 0u) {return 0;}
    TsubUnpackDevicePhaseGuard arena_phase(0, transport_restore_delta_write_mask(), "tsub_restore_delta_unpack_dev");
    struct particle_data *P_d = arena_phase.phase.p;
    struct gas_cell_data *C_d = arena_phase.phase.cell;
    const int ntot = NumPart;
    const int max_gas = All.MaxPartGas;
    const integertime ti_cur = All.Ti_Current;
    const auto *src_arr = reinterpret_cast<const struct transport_restore_delta_payload *>(d_buf);
    try {
        using Exec = Kokkos::DefaultExecutionSpace;
        const Exec exec;
#if defined(KOKKOS_ENABLE_HIP)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 64);
#elif defined(KOKKOS_ENABLE_CUDA)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 128);
#else
        const Kokkos::TeamPolicy<Exec> policy(exec, n, Kokkos::AUTO);
#endif
        arena_phase.submitted = true;
        Kokkos::parallel_for("tsub_restore_delta_unpack_dev", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const int k = team.league_rank();
                const int s = d_slots[k];
                if(s < 0 || s >= ntot) {return;}
                const auto &src = src_arr[k];
                const bool is_gas = (src.Type == 0 && s < max_gas);
                transport_restore_delta_unpack_with_policy(
                    P_d[s], is_gas ? &C_d[s] : nullptr, is_gas, ti_cur, src,
                    TsubRestoreDeltaTeamPolicy<Kokkos::TeamPolicy<Exec>::member_type>{team});
            });
        if(class_id >= 0) {
            g_transport_setup_pending = true;
            if(tsub_check_launch_error_unfenced("tsub_restore_delta_unpack_dev", n)) {return -1;}
        } else if(h_slots) {
            exec.fence("tsub_restore_delta_unpack_dev_fence");
            if(gizmo_gpu_check_last_error("tsub_restore_delta_unpack_dev", n, 0)) {return -1;}
        } else {
            if(tsub_check_launch_error_unfenced("tsub_restore_delta_unpack_dev", n)) {return -1;}
        }
    } catch(...) {
        try { Kokkos::fence("tsub_restore_delta_unpack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_restore_delta_unpack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_restore_delta_unpack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}
#endif /* TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_DELTA */

#ifdef TRANSPORT_SUBCYCLE
/* Coalesced team visitors sharing the exact SSOT field order of transport_substep_ghost_fields
 * and transport_gradient_ghost_fields (hydro_pair_types.h). Every lane in a team takes the
 * same slot branch and visits disjoint byte ranges in lockstep, eliminating scalar per-byte
 * copy serialization across ~1-2 KB CR/RT ghost records while remaining bit-identical to host. */
template <class TeamMember>
struct transport_field_team_packer {
    const TeamMember &team;
    char *dst;
    template <typename T>
    KOKKOS_INLINE_FUNCTION void operator()(const T &field) {
        if constexpr (sizeof(T) >= 32) {
            tsub_team_copy_bytes(team, dst, &field, sizeof(T));
        } else {
            Kokkos::single(Kokkos::PerTeam(team), [&]() { memcpy(dst, &field, sizeof(T)); });
        }
        dst += sizeof(T);
    }
};

template <class TeamMember>
struct transport_field_team_unpacker {
    const TeamMember &team;
    const char *src;
    template <typename T>
    KOKKOS_INLINE_FUNCTION void operator()(T &field) {
        if constexpr (sizeof(T) >= 32) {
            tsub_team_copy_bytes(team, &field, src, sizeof(T));
        } else {
            Kokkos::single(Kokkos::PerTeam(team), [&]() { memcpy(&field, src, sizeof(T)); });
        }
        src += sizeof(T);
    }
};

/* Generic device-side compact ghost pack/unpack directly against canonical HBM P[]/CellP[]
 * (eliminates host NVLink-C2C random scatter/gather of 4+ KB CellP structs during subcycle
 * ghost refreshes under TRANSPORT_SUBCYCLE_COOLING / CR / generic RT configs). */
static int transport_substep_generic_ghost_pack_device_impl(const int *d_slots, char *d_buf, int n, size_t rb, bool unfenced)
{
    const size_t expected_rb = transport_substep_ghost_record_bytes_ssot();
    if(expected_rb == 0 || rb != expected_rb
       || gizmo_gpu_default_space_is_host()
       || gizmo_particle_storage_is_device_resident() == 0) {
        return 0;
    }
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    struct particle_data *P_d = P;
    struct gas_cell_data *C_d = CellP;
    const int ngas = N_gas;
    const int ntot = NumPart;
    try {
        using Exec = Kokkos::DefaultExecutionSpace;
        const Exec exec;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 64);
#else
        const Kokkos::TeamPolicy<Exec> policy(exec, n, Kokkos::AUTO);
#endif
        Kokkos::parallel_for("tsub_ghost_pack_dev", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const int k = team.league_rank();
                const int s = d_slots[k];
                char *dst = d_buf + (size_t)k * rb;
                if(s < 0 || s >= ntot || s >= ngas || P_d[s].Type != 0) {
                    tsub_team_zero_bytes(team, dst, rb);
                    return;
                }
                transport_field_team_packer<Kokkos::TeamPolicy<Exec>::member_type> packer{team, dst};
                transport_substep_ghost_fields(P_d[s], C_d[s], packer);
            });
        if(unfenced) {
            if(tsub_check_launch_error_unfenced("tsub_ghost_pack_dev", n)) {return -1;}
        } else if(ghost_pack_fence_deferred()) {
            if(tsub_check_launch_error_unfenced("tsub_ghost_pack_dev", n)) {return -1;}
            ghost_pack_note_deferred_launch(transport_subcycle_pack_finish_deferred, n);
        } else {
            exec.fence("tsub_ghost_pack_dev_fence");
            ghost_plan_device_recv_fenced();
            transport_substep_async_note_fenced();
            if(gizmo_gpu_check_last_error("tsub_ghost_pack_dev", n, 0)) {return -1;}
        }
    } catch(...) {
        try { Kokkos::fence("tsub_ghost_pack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_substep_generic_ghost_pack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_substep_generic_ghost_pack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}

int transport_substep_generic_ghost_pack_device(const int *d_slots, char *d_buf, int n, size_t rb)
{
    return transport_substep_generic_ghost_pack_device_impl(d_slots, d_buf, n, rb, /*unfenced=*/false);
}

int transport_substep_generic_ghost_pack_device_enqueue(const int *d_slots, char *d_buf, int n, size_t rb)
{
    return transport_substep_generic_ghost_pack_device_impl(d_slots, d_buf, n, rb, /*unfenced=*/true);
}

int transport_substep_generic_ghost_unpack_device(const int *d_slots, const char *d_buf, int n, size_t rb,
                                                  const int * /*h_slots*/, int /*class_id*/)
{
    const size_t expected_rb = transport_substep_ghost_record_bytes_ssot();
    if(expected_rb == 0 || rb != expected_rb
       || gizmo_gpu_default_space_is_host()
       || gizmo_particle_storage_is_device_resident() == 0) {
        return 0;
    }
    if(n == -2) {transport_substep_async_drain("tsub_ghost_unpack_host_fb"); return 1;}
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    TsubUnpackDevicePhaseGuard arena_phase(particle_arena::fields(particle_arena::FG_GEOM),
                                           transport_substep_generic_write_mask(), "tsub_ghost_unpack_dev");
    struct particle_data *P_d = arena_phase.phase.p;
    struct gas_cell_data *C_d = arena_phase.phase.cell;
    const int ntot = NumPart;
    try {
        using Exec = Kokkos::DefaultExecutionSpace;
        const Exec exec;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 64);
#else
        const Kokkos::TeamPolicy<Exec> policy(exec, n, Kokkos::AUTO);
#endif
        arena_phase.submitted = true;
        Kokkos::parallel_for("tsub_ghost_unpack_dev", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const int k = team.league_rank();
                const int s = d_slots[k];
                if(s < 0 || s >= ntot || P_d[s].Type != 0) {return;}
                transport_field_team_unpacker<Kokkos::TeamPolicy<Exec>::member_type> unpacker{team, d_buf + (size_t)k * rb};
                transport_substep_ghost_fields(P_d[s], C_d[s], unpacker);
            });
        /* Stream-ordered on DefaultExecutionSpace: callers record gx_plan_recv_slot_record /
         * gx_plan_recv_reader_record to protect d_buf reuse, and downstream GPU consumers execute
         * on the same default stream (OTH-06 S1). Launch-only check avoids __managed__ read in flight. */
        if(tsub_check_launch_error_unfenced("tsub_ghost_unpack_dev", n)) {return 1;}
    } catch(...) {
        try { Kokkos::fence("tsub_ghost_unpack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_substep_generic_ghost_unpack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_substep_generic_ghost_unpack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    return 1;
}

#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
int transport_gradient_ghost_pack_device(const int *d_slots, char *d_buf, int n, size_t rb)
{
    const size_t expected_rb = transport_gradient_ghost_record_bytes_ssot();
    if(expected_rb == 0 || rb != expected_rb
       || gizmo_gpu_default_space_is_host()
       || gizmo_particle_storage_is_device_resident() == 0) {
        return 0;
    }
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    const struct particle_data *P_d = P;
    struct gas_cell_data *C_d = CellP;
    const int ngas = N_gas;
    const int ntot = NumPart;
    try {
        using Exec = Kokkos::DefaultExecutionSpace;
        const Exec exec;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 64);
#else
        const Kokkos::TeamPolicy<Exec> policy(exec, n, Kokkos::AUTO);
#endif
        Kokkos::parallel_for("tsub_grad_pack_dev", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const int k = team.league_rank();
                const int s = d_slots[k];
                char *dst = d_buf + (size_t)k * rb;
                if(s < 0 || s >= ntot || s >= ngas || P_d[s].Type != 0) {
                    tsub_team_zero_bytes(team, dst, rb);
                    return;
                }
                transport_field_team_packer<Kokkos::TeamPolicy<Exec>::member_type> packer{team, dst};
                transport_gradient_ghost_fields(C_d[s], packer);
            });
        if(ghost_pack_fence_deferred()) {
            if(tsub_check_launch_error_unfenced("tsub_grad_pack_dev", n)) {return -1;}
            ghost_pack_note_deferred_launch(transport_subcycle_pack_finish_deferred, n);
        } else {
            exec.fence("tsub_grad_pack_dev_fence");
            ghost_plan_device_recv_fenced();
            transport_substep_async_note_fenced();
            if(gizmo_gpu_check_last_error("tsub_grad_pack_dev", n, 0)) {return -1;}
        }
    } catch(...) {
        try { Kokkos::fence("tsub_grad_pack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_gradient_ghost_pack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_gradient_ghost_pack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}

int transport_gradient_ghost_unpack_device(const int *d_slots, const char *d_buf, int n, size_t rb,
                                           const int * /*h_slots*/, int /*class_id*/)
{
    const size_t expected_rb = transport_gradient_ghost_record_bytes_ssot();
    if(expected_rb == 0 || rb != expected_rb
       || gizmo_gpu_default_space_is_host()
       || gizmo_particle_storage_is_device_resident() == 0) {
        return 0;
    }
    if(n == -2) {transport_substep_async_drain("tsub_grad_unpack_host_fb"); return 1;}
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    TsubUnpackDevicePhaseGuard arena_phase(particle_arena::fields(particle_arena::FG_GEOM),
                                           transport_gradient_write_mask(), "tsub_grad_unpack_dev");
    const struct particle_data *P_d = arena_phase.phase.p;
    struct gas_cell_data *C_d = arena_phase.phase.cell;
    const int ntot = NumPart;
    try {
        using Exec = Kokkos::DefaultExecutionSpace;
        const Exec exec;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 64);
#else
        const Kokkos::TeamPolicy<Exec> policy(exec, n, Kokkos::AUTO);
#endif
        arena_phase.submitted = true;
        Kokkos::parallel_for("tsub_grad_unpack_dev", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const int k = team.league_rank();
                const int s = d_slots[k];
                if(s < 0 || s >= ntot || P_d[s].Type != 0) {return;}
                transport_field_team_unpacker<Kokkos::TeamPolicy<Exec>::member_type> unpacker{team, d_buf + (size_t)k * rb};
                transport_gradient_ghost_fields(C_d[s], unpacker);
            });
        /* Stream-ordered on DefaultExecutionSpace: callers record gx_plan_recv_slot_record /
         * gx_plan_recv_reader_record to protect d_buf reuse, and downstream GPU consumers execute
         * on the same default stream (OTH-06 S1). Launch-only check avoids __managed__ read in flight. */
        if(tsub_check_launch_error_unfenced("tsub_grad_unpack_dev", n)) {return 1;}
    } catch(...) {
        try { Kokkos::fence("tsub_grad_unpack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_gradient_ghost_unpack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_gradient_ghost_unpack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    return 1;
}
#endif /* TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS */
#endif /* TRANSPORT_SUBCYCLE */

#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
/* Publish a repaired CSR only after all metadata and pairs are complete.
 * The ordinary one-shot copy avoids growing the pinned staging pool. */
bool transport_install_repaired_csr(const int *active, const int64_t *offsets, const int *neighbors,
                                    int rows, int64_t pairs)
{
    const size_t active_bytes = (size_t)rows * sizeof(int);
    const size_t offset_bytes = ((size_t)rows + 1) * sizeof(int64_t);
    const size_t pair_bytes = (size_t)pairs * sizeof(int);
    if(!gizmo_device_has_room(active_bytes + offset_bytes + pair_bytes, 0.5)) {return false;}
    gpu_neighbor_list_t csr{};
    csr.num_active = csr.row_capacity = rows;
    csr.total_pairs = csr.pair_capacity = pairs;
    csr.d_active = (int *)gizmo_gpu_alloc_shared(active_bytes, "tsub_repair_active");
    csr.offsets = (int64_t *)gizmo_gpu_alloc_shared(offset_bytes, "tsub_repair_offsets");
    csr.neighbors = pairs ? (int *)gizmo_gpu_alloc_device(pair_bytes, "tsub_repair_neighbors") : nullptr;
    if(!csr.d_active || !csr.offsets || (pairs && !csr.neighbors)) {
        gpu_ngb_list_free_unfenced(csr);
        return false;
    }
    memcpy(csr.d_active, active, active_bytes);
    memcpy(csr.offsets, offsets, offset_bytes);
    try {
        if(pairs) {gizmo_gpu_copy_to_device(csr.neighbors, neighbors, pair_bytes);}
    } catch(...) {
        hydro_substep_release_fence_checked("tsub_repair_copy", "transport_install_repaired_csr");
        gpu_ngb_list_free_unfenced(csr);
        throw;
    }
    gizmo_sym_neighbor_list_device = csr;
    gizmo_sym_neighbor_list.num_active = rows;
    gizmo_sym_neighbor_list.total_pairs = pairs;
    return true;
}

static bool g_transport_level_gpu_active = false;
using TsubTdtWireType = decltype(gas_cell_data::Transport_Dt_Subcycle);

int transport_level_tdt_pack_device(const int *d_slots, char *d_buf, int n, size_t rb)
{
    if(rb != sizeof(TsubTdtWireType)
       || gizmo_particle_storage_is_device_resident() == 0) {
        return 0;
    }
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    const struct particle_data *P_d = P;
    const struct gas_cell_data *C_d = CellP;
    const int ngas = N_gas;
    const int ntot = NumPart;
    auto *dst_arr = reinterpret_cast<TsubTdtWireType *>(d_buf);
    try {
        Kokkos::DefaultExecutionSpace exec;
        Kokkos::parallel_for("tsub_tdt_pack_dev", Kokkos::RangePolicy<>(exec, 0, n),
            KOKKOS_LAMBDA(const int k) {
                const int s = d_slots[k];
                if(s < 0 || s >= ntot || s >= ngas || P_d[s].Type != 0) {
                    dst_arr[k] = (TsubTdtWireType)0;
                } else {
                    dst_arr[k] = C_d[s].Transport_Dt_Subcycle;
                }
            });
        if(ghost_pack_fence_deferred()) {
            if(tsub_check_launch_error_unfenced("tsub_tdt_pack_dev", n)) {return -1;}
            ghost_pack_note_deferred_launch(transport_subcycle_pack_finish_deferred, n);
        } else {
            exec.fence("tsub_tdt_pack_dev_fence");
            g_transport_setup_pending = false;
            ghost_plan_device_recv_fenced();
            if(gizmo_gpu_check_last_error("tsub_tdt_pack_dev", n, 0)) {return -1;}
        }
    } catch(...) {
        try { Kokkos::fence("tsub_tdt_pack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_level_tdt_pack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_level_tdt_pack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}

int transport_level_tdt_unpack_device(const int *d_slots, const char *d_buf, int n, size_t rb,
                                      const int *h_slots, int class_id)
{
    if(rb != sizeof(TsubTdtWireType)
       || gizmo_particle_storage_is_device_resident() == 0) {
        return 0;
    }
    if(n == -2) {transport_subcycle_gpu_finish_setup(); return 1;}
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    const struct particle_data *P_d = P;
    struct gas_cell_data *C_d = CellP;
    const int ntot = NumPart;
    const auto *src_arr = reinterpret_cast<const TsubTdtWireType *>(d_buf);
    try {
        const Kokkos::DefaultExecutionSpace exec;
        Kokkos::parallel_for("tsub_tdt_unpack_dev", Kokkos::RangePolicy<>(exec, 0, n),
            KOKKOS_LAMBDA(const int k) {
                const int s = d_slots[k];
                if(s < 0 || s >= ntot || P_d[s].Type != 0) {return;}
                C_d[s].Transport_Dt_Subcycle = src_arr[k];
            });
        const bool plan_async = (h_slots != nullptr || class_id >= 0);
        if(plan_async && g_transport_level_gpu_active) {
            g_transport_setup_pending = true;
            if(tsub_check_launch_error_unfenced("tsub_tdt_unpack_dev", n)) {return 1;}
        } else if(plan_async) {
            exec.fence("tsub_tdt_unpack_dev_fence");
            if(gizmo_gpu_check_last_error("tsub_tdt_unpack_dev", n, 0)) {return 1;}
        } else {
            if(tsub_check_launch_error_unfenced("tsub_tdt_unpack_dev", n)) {return 1;}
        }
    } catch(...) {
        try { Kokkos::fence("tsub_tdt_unpack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_level_tdt_unpack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_level_tdt_unpack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    return 1;
}

/* Device-callable exact mirror of transport_level_own_step() / timestep.cc:416-575. */
static KOKKOS_INLINE_FUNCTION double tsub_own_step_device(
    int i, double dt_i, struct particle_data *pp, struct gas_cell_data *cell)
{
    const double tdt = cell[i].Transport_Dt_Subcycle;
    if(tdt > 0 && tdt < dt_i) {return tdt;}
    const double L_particle = pp[i].Get_Particle_Size();
    double tdt_now = MAX_REAL_NUMBER;
#if defined(COSMIC_RAY_FLUID) && !defined(SUPER_TIMESTEP_DIFFUSION)
    for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
        if(Get_Gas_CosmicRayPressure(i, k, cell) > 1.0e-20 && cell[i].CosmicRayEnergy[k] > 0) {
            double kappa_cr_eff = fabs(cell[i].CosmicRayDiffusionCoeff[k]) * cosmicrayfluid_rsol_corrfac(k);
            const double cr_m1_speed = CRFLUID_REDUCED_C_CODE(k);
            const double cr_speed = DMAX(DMIN(cr_m1_speed, (double)cell[i].MaxSignalVel),
                                         DMIN(cr_m1_speed, kappa_cr_eff / (L_particle * All.cf_atime)));
            const double dt_cr = 0.4 * (L_particle * All.cf_atime) / cr_speed;
            tdt_now = DMIN(tdt_now, dt_cr);
        }
    }
#endif
#ifdef RADTRANSFER
    const double csnd = 0.5 * cell[i].MaxSignalVel;
    double courant_fac = All.CourantFac;
#ifdef EOS_ELASTIC
#ifdef EOS_TYPES_DEFAULTGAS_AND_SOLIDS
    if(solid_material_is_elastic(cell[i].CompositionType) || cell[i].ElasticImpedanceNeighbour)
#endif
    courant_fac = DMIN(courant_fac, ELASTIC_IMPEDANCE_COURANT_MAX);
#endif
    double dt_courant = courant_fac * (L_particle * All.cf_atime) / csnd;
#if defined(SINK_WIND_SPAWN) && !defined(SINK_RIAF_SUBEDDINGTON_MODEL)
    if(pp[i].ID == All.SpawnedWindCellID) {dt_courant *= 0.5;}
#endif
    double dt_prefac_diffusion = 0.5;
#if (defined(GALSF) || defined(DIFFUSION_OPTIMIZERS)) && !defined(MHD_NON_IDEAL)
    dt_prefac_diffusion = 1.8;
#endif
    double dt_rad = 1.e10 * dt_i;
#if (defined(RT_OTVET) || defined(RT_FLUXLIMITEDDIFFUSION)) && defined(RT_COMPGRAD_EDDINGTON_TENSOR) && !defined(RT_EVOLVE_FLUX)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
#if defined(RT_SOLVER_EXPLICIT)
        double gradETmag = cell[i].Gradients.Rad_E_gamma_ET[kf].norm_sq();
        double L_ETgrad_inv = sqrt(gradETmag) / (1.e-37 + cell[i].Rad_E_gamma[kf] * cell[i].Density / pp[i].Mass);
        double L_RT_diffusion = DMIN(L_particle, 1. / (3. * L_ETgrad_inv)) * All.cf_atime;
        double dt_rt_diffusion = dt_prefac_diffusion * L_RT_diffusion * L_RT_diffusion / (MIN_REAL_NUMBER + rt_diffusion_coefficient(i, kf, cell));
        double dt_advective = dt_rt_diffusion * DMAX(1, DMAX(L_particle, 1. / (MIN_REAL_NUMBER + L_ETgrad_inv)) * All.cf_atime / L_RT_diffusion);
        double dt_rt_work = All.CourantFac * DMIN(L_RT_diffusion / csnd, L_particle * All.cf_atime / ((2. / 3.) * sqrt(cell[i].Rad_E_gamma[kf] / pp[i].Mass)));
#ifdef RT_FLUXLIMITER
        if(dt_advective > dt_rt_diffusion) {dt_rt_diffusion *= 1. + (1. - cell[i].Rad_Flux_Limiter[kf]) * DMAX(0, (dt_advective / dt_rt_diffusion - 1.));}
        dt_advective = All.CourantFac * 0.5 * (L_particle * All.cf_atime) / C_LIGHT_CODE_REDUCED;
        dt_rt_diffusion = DMAX(dt_rt_diffusion, dt_advective);
        dt_rt_work /= MIN_REAL_NUMBER + cell[i].Rad_Flux_Limiter[kf];
        if((cell[i].Rad_Flux_Limiter[kf] <= 0) || (dt_rt_diffusion <= 0)) {dt_rt_diffusion = 1.e9 * dt_i;}
#endif
        if((cell[i].Rad_E_gamma[kf] <= MIN_REAL_NUMBER) || (cell[i].Rad_E_gamma_Pred[kf] <= MIN_REAL_NUMBER)) {dt_rt_diffusion = dt_advective;}
#ifdef SUPER_TIMESTEP_DIFFUSION
        dt_advective = dt_rt_diffusion * DMAX(1, DMAX(L_particle, 1. / (MIN_REAL_NUMBER + L_ETgrad_inv)) * All.cf_atime / L_RT_diffusion);
        if(dt_advective < dt_rad) {dt_rad = dt_advective;}
#else
        if(dt_rt_diffusion < dt_rad) {dt_rad = dt_rt_diffusion;}
        if(dt_rt_work < dt_rad) {dt_rad = dt_rt_work;}
#endif
#endif /* RT_SOLVER_EXPLICIT */
#if defined(RT_RAD_PRESSURE_FORCES)
        double gradErad = cell[i].Gradients.Rad_E_gamma_ET[kf].norm_sq();
        double radacc = 0;
        if(cell[i].Density > 0) {radacc = cell[i].flux_limiter(kf) * (sqrt(gradErad) / cell[i].Density) / All.cf_atime;}
        if(gradErad > 0 && radacc > 0) {
            double dt_radacc = sqrt(2 * All.ErrTolIntAccuracy * All.cf_atime * KERNEL_CORE_SIZE * DMAX(ForceSoftening_KernelRadius_P(i, pp), (double)pp[i].KernelRadius) / radacc);
            if(dt_radacc < dt_rad) {dt_rad = dt_radacc;}
        }
#endif
    }
#endif /* FLD / OTVET */
#if defined(RT_M1) || defined(RT_LOCALRAYGRID)
    {
        double v_face_mag = 0;
#if defined(CBE_INTEGRATOR_RADIATION) && !defined(FREEZE_HYDRO)
        v_face_mag = pp[i].Vel.norm() / All.cf_atime;
#endif
        dt_courant = All.CourantFac * (L_particle * All.cf_atime) / (C_LIGHT_CODE_REDUCED + v_face_mag);
#if defined(SINGLE_STAR_STARFORGE_DEFAULTS)
        dt_courant = 0.4 * (L_particle * All.cf_atime) / (C_LIGHT_CODE_REDUCED + v_face_mag);
#ifdef SINK_WIND_SPAWN
        if((cell[i].MaxSignalVel > 0.5 * C_LIGHT_CODE_REDUCED) || (pp[i].ID == All.SpawnedWindCellID && pp[i].Type == 0)) {dt_courant *= 0.5;}
#endif
#endif
#if defined(GALSF) && !defined(SINGLE_STAR_SINK_DYNAMICS) && defined(GALSF_FB_FIRE_STELLAREVOLUTION)
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            double dt_rt_diffusion = dt_prefac_diffusion * (L_particle * All.cf_atime) * (L_particle * All.cf_atime) / (MIN_REAL_NUMBER + rt_diffusion_coefficient(i, kf, cell));
            if((cell[i].Rad_E_gamma[kf] <= MIN_REAL_NUMBER) || (cell[i].Rad_E_gamma_Pred[kf] <= MIN_REAL_NUMBER) || (cell[i].Rad_E_gamma[kf] < 1.e-5 * pp[i].Mass * cell[i].InternalEnergy)) {dt_rt_diffusion = 1.e10 * dt_i;}
            dt_rad = DMIN(dt_rad, dt_rt_diffusion);
        }
        dt_rad = DMAX(dt_rad, dt_courant);
        if(All.ComovingIntegrationOn) {dt_courant = DMAX(dt_courant, DMIN(dt_rad, 1.e3 * dt_courant));}
#endif
        if(dt_courant < dt_rad) {dt_rad = dt_courant;}
    }
#endif /* RT_M1 || RT_LOCALRAYGRID */
#if defined(RT_CHEM_PHOTOION) && defined(RT_TIMESTEP_LIMIT_RECOMBINATION)
    {
        double ne_cgs = (cell[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_NHCGS);
        double dt_recombination = All.CourantFac * (3.3e12 / ne_cgs) / UNIT_TIME_IN_CGS;
        double dt_change = 1.e10 * dt_i;
        if((cell[i].Rad_E_gamma[RT_FREQ_BIN_H0] > 0) && (fabs(cell[i].Dt_Rad_E_gamma[RT_FREQ_BIN_H0]) > 0)) {
            dt_change = cell[i].Rad_E_gamma[RT_FREQ_BIN_H0] / fabs(cell[i].Dt_Rad_E_gamma[RT_FREQ_BIN_H0]);
        }
        dt_recombination = DMIN(DMAX(dt_recombination, dt_change), DMAX(dt_courant, dt_rad));
        if(dt_recombination < dt_rad) {dt_rad = dt_recombination;}
    }
#endif
    (void)csnd; (void)dt_prefac_diffusion;
    tdt_now = DMIN(tdt_now, dt_rad);
#endif /* RADTRANSFER */
    return tdt_now;
}

int transport_level_precompute_own_tdt_gpu(const int *d_active, int rows)
{
    if(rows <= 0) {return 1;}
    if(!d_active || gizmo_gpu_default_space_is_host()
       || !gizmo_particle_storage_device_reads_in_place()) {
        return 0;
    }
    const int ngas = N_gas;
    struct particle_data *p = P;
    struct gas_cell_data *c = CellP;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        g_transport_setup_pending = true;
        Kokkos::DefaultExecutionSpace exec;
        Kokkos::parallel_for("tsub_precompute_own_tdt", Kokkos::RangePolicy<>(exec, 0, rows),
            KOKKOS_LAMBDA(const int aa) {
                const int i = d_active[aa];
                if(i < 0 || i >= ngas || p[i].Type != 0 || p[i].Mass <= 0) {return;}
                const double dt_i = get_particle_timestep_in_physical(i, p);
                c[i].Transport_Dt_Subcycle = tsub_own_step_device(i, dt_i, p, c);
            });
        if(tsub_check_launch_error_unfenced("tsub_precompute_own_tdt", rows)) {return -1;}
    } catch(...) {
        try { Kokkos::fence("tsub_precompute_own_tdt_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_level_precompute_own_tdt_gpu: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        g_transport_setup_pending = false;
        gizmo_request_controlled_stop(90009001, "transport_level_precompute_own_tdt_gpu: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}

/* These views are live from the first timestep calculation to the last
 * stride exchange. Device work and staging use the same ordered stream. */
static struct {
    double *dt = nullptr;
    double *slot_tdt = nullptr;
    int *need = nullptr;
    int *next_stride = nullptr;
    int *send_slots = nullptr;
    int *halo = nullptr;
    int *host_result = nullptr;
    uint64_t stamp = 0;
    bool stride_pending = false;
    bool sorted_rows = false;
    bool borrowed_send_slots = false;
    bool export_active_rows = false;
    const int *neighbors = nullptr;
    const int *active = nullptr;
    const int64_t *offsets = nullptr;
    int64_t pairs = 0;
    int rows = 0, slots = 0, sends = 0, ghosts = 0, ghost_base = 0, sweeps = 0;
} g_level_device;

void transport_level_gpu_end(const int *neighbors, int64_t pairs)
{
    if(g_level_device.rows == 0) {
        if(g_level_device.borrowed_send_slots) {
            ghost_send_slots_borrow_end();
            g_level_device.borrowed_send_slots = false;
        }
        return;
    }
    transport_subcycle_gpu_finish_setup();
    g_transport_level_gpu_active = false;
    if(g_level_device.stride_pending) {
        hydro_substep_release_fence_checked("tsub_level_release", "transport_level_gpu_end");
    }
    if(g_level_device.borrowed_send_slots) {
        ghost_send_slots_borrow_end();
    }
    g_substep_uploaded_sorted_rows = (neighbors && g_level_device.sorted_rows) ? g_level_device.rows : 0;
    g_level_device = {};
    g_substep_uploaded_neighbors = neighbors;
    g_substep_uploaded_pairs = pairs;
    g_substep_dev_pool_acquiring = 0;
}

static int transport_level_gpu_error(const char *reason)
{
    try { Kokkos::fence("tsub_level_recover"); }
    catch(...) {
        gizmo_fatal_hard_exit_reviewed(90009003, "transport level recovery fence failed",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
    gizmo_request_controlled_stop(7716, reason, __FILE__, __LINE__, __FUNCTION__);
    return 0;
}

static bool transport_level_reserve_host_result(size_t host_count)
{
    if(host_count > g_substep_level_host_capacity) {
        /* Keep old pinned allocations until shutdown to avoid a HIP host-free
         * device sync. Doubling bounds the total capacity of retired buffers. */
        try {
            if(g_substep_level_host_result) {
                g_substep_level_retired_host_results.reserve(g_substep_level_retired_host_results.size() + 1);
            }
            const size_t capacity = std::max(host_count, 2 * g_substep_level_host_capacity);
            int *fresh = (int *)gizmo_gpu_alloc_pinned_host(capacity * sizeof(int), "tsub_level_host_stride");
            if(fresh) {
                if(g_substep_level_host_result) {
                    g_substep_level_retired_host_results.push_back(g_substep_level_host_result);
                }
                g_substep_level_host_result = fresh;
                g_substep_level_host_capacity = capacity;
            }
        } catch(const std::bad_alloc &) {}
    }
    return host_count <= g_substep_level_host_capacity;
}

int transport_level_gpu_begin(const int *active, const int64_t *offsets, const int *neighbors,
                              int rows, int64_t pairs, int slots,
                              const struct gpu_neighbor_list_t *dev_csr,
                              int tdt_already_computed)
{
    hydro_substep_dev_cache_clear_uploaded_csr();
    const bool hbm_discrete = !gizmo_gpu_memory_is_host_coherent();
    const bool have_dev_csr = dev_csr && dev_csr->d_active && dev_csr->offsets
                           && (pairs == 0 || dev_csr->neighbors)
                           && dev_csr->num_active == rows && dev_csr->total_pairs == pairs;
    if(rows <= 0 || slots <= 0 || gizmo_gpu_default_space_is_host()
       || !gizmo_particle_storage_device_reads_in_place()
       || (!have_dev_csr && (!active || !offsets || (pairs > 0 && !neighbors)))
       || !((hbm_discrete && (have_dev_csr || rows >= 256))
            || gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, rows))) {return 0;}

    const int ghosts = ghost_get_num_ghosts(), ghost_base = ghost_get_num_local();
    const int gas_slots = N_gas + ghosts;
    const size_t row_int = (size_t)rows * sizeof(int);
    const size_t pair_bytes = (size_t)(pairs > 0 ? pairs : 1) * sizeof(int);
    const size_t offset_bytes = ((size_t)rows + 1) * sizeof(int64_t);
    const size_t tdt_bytes = pairs > gas_slots ? (size_t)gas_slots * sizeof(double) : 0;
    const bool grow_rows = !have_dev_csr && (!g_substep_dev_offsets || !g_substep_dev_active || g_substep_dev_csr_rows_cap < rows);
    const bool grow_pairs = !have_dev_csr && (!g_substep_dev_neighbors || g_substep_dev_csr_pairs_cap < pairs);
    const size_t dt_bytes = std::max(2 * (size_t)rows, (size_t)16) * sizeof(double);
    const size_t need_bytes = row_int + 3 * sizeof(int);
    const size_t scratch_bytes = dt_bytes + tdt_bytes + need_bytes;
    const bool grow_scratch = g_substep_level_scratch_capacity < scratch_bytes;
    const size_t bytes = (grow_scratch ? scratch_bytes : 0)
        + (grow_rows ? offset_bytes + row_int : 0)
        + (grow_pairs ? pair_bytes : 0);
    g_substep_dev_pool_acquiring = 1;  /* The headroom query can trim idle pools. */
    if(bytes > 0 && !gizmo_device_has_room(bytes, 0.5)) {
        g_substep_dev_pool_acquiring = 0;
        return 0;
    }
    g_level_device.rows = rows;
    g_level_device.export_active_rows = !active && have_dev_csr;
    g_level_device.pairs = pairs;
    g_level_device.slots = slots;
    g_level_device.sends = 0;
    g_level_device.ghosts = ghosts;
    g_level_device.ghost_base = ghost_base;
    if((grow_rows && (g_substep_dev_offsets || g_substep_dev_active))
       || (grow_pairs && g_substep_dev_neighbors)
       || (grow_scratch && (g_substep_level_scratch || g_substep_level_stride_scratch))) {
        try {Kokkos::DefaultExecutionSpace().fence("tsub_level_grow");}
        catch(...) {return false;}
    }
    if(grow_rows) {
        if(g_substep_dev_offsets) {gizmo_gpu_free_device_unfenced(g_substep_dev_offsets);}
        if(g_substep_dev_active) {gizmo_gpu_free_device_unfenced(g_substep_dev_active);}
        g_substep_dev_offsets = (int64_t *)gizmo_gpu_alloc_device(offset_bytes, "tsub_dev_offsets");
        g_substep_dev_offsets_have_starts = false;
        g_substep_dev_active = (int *)gizmo_gpu_alloc_device(row_int, "tsub_dev_active");
        g_substep_dev_csr_rows_cap = (g_substep_dev_offsets && g_substep_dev_active) ? rows : 0;
    }
    if(grow_pairs) {
        if(g_substep_dev_neighbors) {gizmo_gpu_free_device_unfenced(g_substep_dev_neighbors);}
        g_substep_dev_neighbors = (int *)gizmo_gpu_alloc_device(pair_bytes, "tsub_dev_neighbors");
        g_substep_dev_csr_pairs_cap = g_substep_dev_neighbors ? pairs : 0;
    }
    if(grow_scratch) {
        char *fresh = (char *)gizmo_gpu_alloc_device(scratch_bytes, "tsub_level_scratch");
        if(!fresh) {
            transport_level_gpu_end(nullptr, 0);
            return 0;
        }
        if(g_substep_level_scratch) {gizmo_gpu_free_device_unfenced(g_substep_level_scratch);}
        g_substep_level_scratch = fresh;
        g_substep_level_scratch_capacity = scratch_bytes;
    }
    /* The double arrays go first to preserve alignment for every row count. */
    char *scratch = g_substep_level_scratch;
    g_level_device.dt = (double *)scratch;
    scratch += dt_bytes;
    g_level_device.slot_tdt = tdt_bytes ? (double *)scratch : nullptr;
    scratch += tdt_bytes;
    g_level_device.need = (int *)scratch;
    g_level_device.send_slots = nullptr;
    g_level_device.next_stride = nullptr;
    g_level_device.halo = nullptr;
    g_level_device.host_result = nullptr;
    g_level_device.neighbors = have_dev_csr ? dev_csr->neighbors : g_substep_dev_neighbors;
    g_level_device.active = have_dev_csr ? dev_csr->d_active : g_substep_dev_active;
    g_level_device.offsets = have_dev_csr ? dev_csr->offsets : g_substep_dev_offsets;
    if(!g_level_device.active || !g_level_device.offsets || (pairs > 0 && !g_level_device.neighbors)) {
        transport_level_gpu_end(nullptr, 0);
        return 0;
    }
    if(!have_dev_csr) {
        const struct gizmo_gpu_copy_region regions[] = {
            {g_substep_dev_active, active, row_int},
            {g_substep_dev_offsets, offsets, offset_bytes},
            {g_substep_dev_neighbors, neighbors, (size_t)pairs * sizeof(int)}
        };
        if(!gizmo_gpu_copy_to_device_staged_batch(regions, 3)) {
            transport_level_gpu_end(nullptr, 0);
            return 0;
        }
        g_transport_setup_pending = false;
        ghost_plan_device_recv_fenced();
    }
    if(tdt_already_computed) {
        /* Transport_Dt_Subcycle was already published on device before restore:
         * transport_level_gpu_needs() populates dt[] and reduces minmax in one kernel. */
        g_transport_level_gpu_active = true;
        return 1;
    }
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        const int *d_active = g_level_device.active;
        double *dt = g_level_device.dt;
        struct particle_data *p = P;
        struct gas_cell_data *c = CellP;
        Kokkos::DefaultExecutionSpace exec;
        Kokkos::parallel_for("tsub_level_own_step", Kokkos::RangePolicy<>(exec, 0, rows),
            KOKKOS_LAMBDA(int aa) {
                const int i = d_active[aa];
                const double dt_i = get_particle_timestep_in_physical(i, p);
                dt[aa] = dt_i;
                const double own = tsub_own_step_device(i, dt_i, p, c);
                dt[rows + aa] = own;
                c[i].Transport_Dt_Subcycle = own;
            });
        g_transport_setup_pending = true;
        g_transport_level_gpu_active = true;
    } catch(...) {
        transport_level_gpu_error("transport level own timestep failed");
        transport_level_gpu_end(nullptr, 0);
        return 0;
    }
    return 1;
}

int transport_level_gpu_copy_needs(int *host_need)
{
    const int rows = g_level_device.rows;
    if(rows <= 0) {return 1;}
    if(!host_need || !g_level_device.need) {return 0;}
    return gizmo_gpu_copy_from_device_staged(host_need, g_level_device.need, (size_t)rows * sizeof(int));
}

int transport_level_gpu_copy_steps(double *hydro_dt, double *own_dt)
{
    const int rows = g_level_device.rows;
    const size_t bytes = (size_t)rows * sizeof(double);
    return gizmo_gpu_copy_from_device_staged(hydro_dt, g_level_device.dt, bytes)
        && gizmo_gpu_copy_from_device_staged(own_dt, g_level_device.dt + rows, bytes);
}

struct TransportLevelScheduleSummary {
    int class_counts[16];
    int k_min_local;
    int is_unsorted;
};

struct TransportLevelSchedVal {
    int cnt[16];
    int kmin;
    int unsorted;
};
static_assert(sizeof(TransportLevelSchedVal) == 18 * sizeof(int)
              && alignof(TransportLevelSchedVal) == alignof(int),
              "TransportLevelSchedVal must match 18 contiguous ints in halo/host_result");

struct TransportLevelSchedReducerDev {
    using reducer = TransportLevelSchedReducerDev;
    using value_type = TransportLevelSchedVal;
    using result_view_type = Kokkos::View<value_type, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    result_view_type d_view;
    int init_kmin;
    KOKKOS_INLINE_FUNCTION TransportLevelSchedReducerDev(value_type *ptr, int s) : d_view(ptr), init_kmin(s) {}
    KOKKOS_INLINE_FUNCTION void join(value_type &dst, const value_type &src) const {
        for(int c = 0; c < 16; ++c) {dst.cnt[c] += src.cnt[c];}
        if(src.kmin < dst.kmin) {dst.kmin = src.kmin;}
        dst.unsorted |= src.unsorted;
    }
    KOKKOS_INLINE_FUNCTION void init(value_type &dst) const {
        for(int c = 0; c < 16; ++c) {dst.cnt[c] = 0;}
        dst.kmin = init_kmin;
        dst.unsorted = 0;
    }
    KOKKOS_INLINE_FUNCTION value_type &reference() const {return *d_view.data();}
    KOKKOS_INLINE_FUNCTION result_view_type view() const {return d_view;}
    /* Inform Kokkos 4.6+ parallel_reduce_needs_fence() that reduction output lands
     * in a device View rather than a host scalar, avoiding a spurious implicit fence. */
    KOKKOS_INLINE_FUNCTION bool references_scalar() const {return false;}
};

int transport_level_gpu_summarize_schedule(int n_classes, int sentinel,
                                           struct TransportLevelScheduleSummary *out)
{
    if(!out || n_classes <= 0 || n_classes > 16) {return 0;}
    for(int c = 0; c < 16; ++c) {out->class_counts[c] = 0;}
    out->k_min_local = sentinel;
    out->is_unsorted = 0;
    if(!g_transport_level_gpu_active) {return 0;}
    const int rows = g_level_device.rows;
    if(rows <= 0) {return 1;}
    const int *d_active = g_level_device.active;
    const uint64_t *strides = g_substep_level_stride_cur == 0
        ? g_substep_level_stride : g_substep_level_stride_alt;
    if(!d_active || !strides) {return 0;}
    const uint32_t stamp_gen = (uint32_t)(g_level_device.stamp >> 32);
    const int span = g_level_device.slots;
    struct SchedVal {
        int cnt[16];
        int kmin;
        int unsorted;
    };
    struct SchedReducer {
        using reducer = SchedReducer;
        using value_type = SchedVal;
        using result_view_type = Kokkos::View<value_type, Kokkos::HostSpace>;
        value_type *value;
        int init_kmin;
        KOKKOS_INLINE_FUNCTION SchedReducer(value_type &v, int s) : value(&v), init_kmin(s) {}
        KOKKOS_INLINE_FUNCTION void join(value_type &dst, const value_type &src) const {
            for(int c = 0; c < 16; ++c) {dst.cnt[c] += src.cnt[c];}
            if(src.kmin < dst.kmin) {dst.kmin = src.kmin;}
            dst.unsorted |= src.unsorted;
        }
        KOKKOS_INLINE_FUNCTION void init(value_type &dst) const {
            for(int c = 0; c < 16; ++c) {dst.cnt[c] = 0;}
            dst.kmin = init_kmin;
            dst.unsorted = 0;
        }
        KOKKOS_INLINE_FUNCTION value_type &reference() const {return *value;}
        KOKKOS_INLINE_FUNCTION result_view_type view() const {return result_view_type(value);}
    };
    SchedVal res{};
    try {
        Kokkos::DefaultExecutionSpace exec;
        SchedReducer reducer(res, sentinel);
        Kokkos::parallel_reduce("tsub_level_sched_summary", Kokkos::RangePolicy<>(exec, 0, rows),
            KOKKOS_LAMBDA(const int aa, SchedVal &v) {
                const int i = d_active[aa];
                const uint64_t tc = (i >= 0 && i < span) ? strides[i] : 0ULL;
                const int ks = ((uint32_t)(tc >> 32) == stamp_gen) ? (int)(uint32_t)tc : 0;
                if(ks < v.kmin) {v.kmin = ks;}
                int cu = 0, s = ks;
                while(s > 1) {s >>= 1; ++cu;}
                const int cc = (cu < n_classes) ? cu : (n_classes - 1);
                v.cnt[cc] += 1;
                if(aa > 0) {
                    const int ip = d_active[aa - 1];
                    const uint64_t tp = (ip >= 0 && ip < span) ? strides[ip] : 0ULL;
                    const int kp = ((uint32_t)(tp >> 32) == stamp_gen) ? (int)(uint32_t)tp : 0;
                    int cpu = 0, sp = kp;
                    while(sp > 1) {sp >>= 1; ++cpu;}
                    if(cu < cpu) {v.unsorted = 1;}
                }
            }, reducer);
        g_level_device.stride_pending = false;
        ghost_plan_device_recv_fenced();
    } catch(...) {return transport_level_gpu_error("transport level schedule summary failed");}
    if(gizmo_gpu_check_last_error("tsub_level_sched_summary", rows)) {return 0;}
    if(res.kmin <= 0) {return 0;}
    for(int c = 0; c < n_classes; ++c) {out->class_counts[c] = res.cnt[c];}
    out->k_min_local = res.kmin;
    out->is_unsorted = res.unsorted;
    return 1;
}

bool transport_level_gpu_tagged_strides(const uint64_t **d_strides_out, uint32_t *stamp_gen_out, int *span_out)
{
    if(!g_transport_level_gpu_active || !g_substep_level_stride || !g_substep_level_stride_alt
       || g_level_device.slots <= 0) {return false;}
    if(d_strides_out) {*d_strides_out = (g_substep_level_stride_cur == 0) ? g_substep_level_stride : g_substep_level_stride_alt;}
    if(stamp_gen_out) {*stamp_gen_out = (uint32_t)(g_level_device.stamp >> 32);}
    if(span_out)      {*span_out      = g_level_device.slots;}
    return true;
}

const int *transport_level_gpu_sorted_active(void)
{
    return (g_substep_dev_active && g_substep_uploaded_sorted_rows > 0) ? g_substep_dev_active
        : (g_level_device.sorted_rows ? g_substep_dev_active : nullptr);
}

bool transport_level_gpu_copy_sorted_host(int rows, int *host_active, int64_t *host_offsets, int64_t *host_starts)
{
    if(rows <= 0) {return true;}
    if(!g_substep_dev_active || !g_substep_dev_offsets || !g_substep_dev_offsets_have_starts
       || g_substep_dev_csr_rows_cap < rows || !host_active || !host_offsets || !host_starts) {
        return false;
    }
    return gizmo_gpu_copy_from_device_staged(host_active, g_substep_dev_active, (size_t)rows * sizeof(int))
        && gizmo_gpu_copy_from_device_staged(host_offsets, g_substep_dev_offsets, ((size_t)rows + 1) * sizeof(int64_t))
        && gizmo_gpu_copy_from_device_staged(host_starts, g_substep_dev_offsets + rows + 1, (size_t)rows * sizeof(int64_t));
}

bool transport_level_gpu_copy_class_pair_ends(const int *row_end, int n_classes, int64_t *class_pair_end_out)
{
    if(n_classes <= 0 || n_classes > 16 || !row_end || !class_pair_end_out) {return false;}
    const int rows = g_level_device.rows;
    if(rows <= 0) {
        for(int c = 0; c < n_classes; ++c) {class_pair_end_out[c] = 0;}
        return true;
    }
    const int64_t *offsets = g_level_device.sorted_rows ? g_substep_dev_offsets : g_level_device.offsets;
    if(!g_transport_level_gpu_active || !offsets) {return false;}
    if(!transport_level_reserve_host_result(32)) {return false;}
    g_level_device.host_result = g_substep_level_host_result;
    struct RowEndsCopy { int v[16]; } re{};
    for(int c = 0; c < n_classes; ++c) {re.v[c] = row_end[c];}
    auto *d_tmp = reinterpret_cast<int64_t *>(g_level_device.dt);
    auto *h_tmp = reinterpret_cast<int64_t *>(g_level_device.host_result);
    constexpr bool tsub_pin_dev_ok =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
    int64_t *end_out = tsub_pin_dev_ok ? h_tmp : d_tmp;
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    try {
        Kokkos::DefaultExecutionSpace exec;
        Kokkos::parallel_for("tsub_level_class_pair_ends", Kokkos::RangePolicy<>(exec, 0, n_classes),
            KOKKOS_LAMBDA(const int c) {
                const int r = re.v[c];
                end_out[c] = (r >= 0 && r <= rows) ? offsets[r] : 0;
            });
        if constexpr (!tsub_pin_dev_ok) {
            Kokkos::deep_copy(exec,
                Kokkos::View<int64_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(h_tmp, (size_t)n_classes),
                Kokkos::View<const int64_t *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(d_tmp, (size_t)n_classes));
        }
        exec.fence("tsub_level_class_pair_ends_fence");
        if(gizmo_gpu_check_last_error("tsub_level_class_pair_ends", n_classes)) {return false;}
    } catch(...) {
        transport_level_gpu_error("transport level class pair ends failed");
        return false;
    }
    for(int c = 0; c < n_classes; ++c) {class_pair_end_out[c] = h_tmp[c];}
    return true;
}

/* Stable class grouping without permuting any edge. When host_active is non-null,
 * publishes ordered host active/offsets/starts in one pinned copy; when host_active
 * is null (device-resident deferred rows), keeps sorted CSR purely in HBM and copies
 * only the n_classes boundary pair counts (<= 128 B). */
bool transport_level_gpu_sort_rows(const int *class_counts, int classes, int *host_active,
                                   int64_t *host_offsets, int64_t *host_starts,
                                   int64_t *class_pair_end_out)
{
    const int rows = g_level_device.rows;
    const int *active = g_level_device.active;
    const int64_t *offsets = g_level_device.offsets;
    if(!g_transport_level_gpu_active || rows <= 0 || classes <= 0 || classes > 16
       || active == g_substep_dev_active || offsets == g_substep_dev_offsets) {return false;}

    const bool copy_host = (host_active != nullptr && host_offsets != nullptr && host_starts != nullptr);
    const size_t offset_count = 2 * (size_t)rows + 1;
    const size_t row_bytes = (size_t)rows * sizeof(int);
    const size_t offset_bytes = offset_count * sizeof(int64_t);
    const size_t host_ints = copy_host ? ((offset_bytes + row_bytes) / sizeof(int)) : 32;
    if(!transport_level_reserve_host_result(host_ints)) {return false;}
    g_level_device.host_result = g_substep_level_host_result;

    if(g_substep_dev_csr_rows_cap < rows || !g_substep_dev_offsets_have_starts) {
        const size_t retained = hydro_substep_dev_csr_pool_bytes();
        if(retained + offset_bytes + row_bytes > GIZMO_SUBSTEP_CSR_RETAIN_CAP_BYTES
           || !gizmo_device_has_room(offset_bytes + row_bytes, 0.5)) {return false;}
        auto *new_offsets = (int64_t *)gizmo_gpu_alloc_device(offset_bytes, "tsub_sorted_offsets");
        auto *new_active = new_offsets ? (int *)gizmo_gpu_alloc_device(row_bytes, "tsub_sorted_active") : nullptr;
        if(!new_active) {
            if(new_offsets) {gizmo_gpu_free_device_unfenced(new_offsets);}
            return false;
        }
        if(g_substep_dev_offsets || g_substep_dev_active) {
            try {Kokkos::DefaultExecutionSpace().fence("tsub_sorted_grow");}
            catch(...) {
                gizmo_gpu_free_device_unfenced(new_offsets);
                gizmo_gpu_free_device_unfenced(new_active);
                return false;
            }
        }
        if(g_substep_dev_offsets) {gizmo_gpu_free_device_unfenced(g_substep_dev_offsets);}
        if(g_substep_dev_active) {gizmo_gpu_free_device_unfenced(g_substep_dev_active);}
        g_substep_dev_offsets = new_offsets;
        g_substep_dev_active = new_active;
        g_substep_dev_csr_rows_cap = rows;
        g_substep_dev_offsets_have_starts = true;
    }
    const uint64_t *strides = g_substep_level_stride_cur == 0
        ? g_substep_level_stride : g_substep_level_stride_alt;
    const uint32_t stamp_gen = (uint32_t)(g_level_device.stamp >> 32);
    const int span = g_level_device.slots;
    int *ordered_active = g_substep_dev_active;
    int64_t *ordered_offsets = g_substep_dev_offsets;
    int64_t *ordered_starts = ordered_offsets + rows + 1;
    auto *degree = reinterpret_cast<int64_t *>(g_level_device.dt);
    auto *h_offsets = reinterpret_cast<int64_t *>(g_level_device.host_result);
    auto *h_active = g_level_device.host_result + offset_bytes / sizeof(int);
    struct ClassRowEnds { int v[16]; } cre{};
    {
        int cum = 0;
        for(int c = 0; c < classes; ++c) {cum += class_counts[c]; cre.v[c] = cum;}
    }
    constexpr bool tsub_pin_dev_ok =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
    try {
        Kokkos::DefaultExecutionSpace exec;
        using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
        const bool fused_small = (!gizmo_gpu_default_space_is_host() && rows <= 256 && !copy_host && class_pair_end_out != nullptr);
#else
        const bool fused_small = false;
#endif
        bool used_fused = false;
        if(fused_small) {
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
            using ScratchInt = Kokkos::View<int *, Kokkos::DefaultExecutionSpace::scratch_memory_space, Unmanaged>;
            using ScratchI64 = Kokkos::View<int64_t *, Kokkos::DefaultExecutionSpace::scratch_memory_space, Unmanaged>;
            const size_t shmem = ScratchInt::shmem_size(256) + ScratchI64::shmem_size(256) + ScratchI64::shmem_size(257);
            const auto pol = Kokkos::TeamPolicy<>(exec, 1, 256).set_scratch_size(0, Kokkos::PerTeam(shmem));
            int64_t *end_out = tsub_pin_dev_ok ? h_offsets : degree;
            auto sort_body = KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                    ScratchInt s_cls(team.team_scratch(0), 256);
                    ScratchI64 s_deg(team.team_scratch(0), 256);
                    ScratchI64 s_off(team.team_scratch(0), 257);
                    const uint32_t last_stride = uint32_t(1) << (classes - 1);
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, rows), [&](const int r) {
                        const int i = active[r];
                        const uint64_t tagged = (i >= 0 && i < span) ? strides[i] : 0ULL;
                        const uint32_t st = ((uint32_t)(tagged >> 32) == stamp_gen) ? (uint32_t)tagged : 0u;
                        int my_c = -1;
                        if(st != 0u) {
                            if(st >= last_stride) {
                                my_c = classes - 1;
                            } else if((st & (st - 1u)) == 0u) {
                                int c = 0; uint32_t s = st;
                                while(s > 1u) {s >>= 1; ++c;}
                                my_c = c;
                            }
                        }
                        s_cls(r) = my_c;
                        s_deg(r) = 0;
                    });
                    team.team_barrier();
                    for(int c = 0; c < classes; ++c) {
                        const int start = (c > 0) ? cre.v[c - 1] : 0;
                        if(cre.v[c] == start) {continue;}
                        Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, rows),
                            [&](const int r, int &before, const bool final) {
                                if(s_cls(r) != c) {return;}
                                if(final) {
                                    const int dst = start + before;
                                    if(dst < rows) {
                                        ordered_active[dst] = active[r];
                                        ordered_starts[dst] = offsets[r];
                                        s_deg(dst) = offsets[r + 1] - offsets[r];
                                    }
                                }
                                ++before;
                            });
                    }
                    team.team_barrier();
                    Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, rows + 1),
                        [&](const int r, int64_t &before, const bool final) {
                            if(final) {
                                ordered_offsets[r] = before;
                                s_off(r) = before;
                            }
                            if(r < rows) {before += s_deg(r);}
                        });
                    team.team_barrier();
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, classes), [&](const int c) {
                        const int r = cre.v[c];
                        end_out[c] = (r >= 0 && r <= rows) ? s_off(r) : 0;
                    });
                };
            if(pol.team_size_max(sort_body, Kokkos::ParallelForTag()) >= 256) {
                Kokkos::parallel_for("tsub_level_sort_small_fused", pol, sort_body);
                if constexpr (!tsub_pin_dev_ok) {
                    Kokkos::deep_copy(exec,
                        Kokkos::View<int64_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unmanaged>(h_offsets, (size_t)classes),
                        Kokkos::View<const int64_t *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged>(degree, (size_t)classes));
                }
                exec.fence("tsub_level_publish_sorted_ends");
                if(gizmo_gpu_check_last_error("tsub_level_publish_sorted_ends", rows)) {return false;}
                used_fused = true;
            }
#endif
        }
        if(!used_fused) {
            int base = 0;
            for(int c = 0; c < classes; c++) {
                if(class_counts[c] == 0) {continue;}
                const uint32_t stride = uint32_t(1) << c;
                const bool is_last = (c == classes - 1);
                const int start = base;
                Kokkos::parallel_scan("tsub_level_stable_class", Kokkos::RangePolicy<>(exec, 0, rows),
                    KOKKOS_LAMBDA(int aa, int &before, bool final) {
                        const int i = active[aa];
                        const uint64_t tagged = (i >= 0 && i < span) ? strides[i] : 0ULL;
                        const uint32_t st = ((uint32_t)(tagged >> 32) == stamp_gen) ? (uint32_t)tagged : 0u;
                        if(st == 0u || (is_last ? (st < stride) : (st != stride))) {return;}
                        if(final) {
                            const int dst = start + before;
                            ordered_active[dst] = i;
                            ordered_starts[dst] = offsets[aa];
                            degree[dst] = offsets[aa + 1] - offsets[aa];
                        }
                        ++before;
                    });
                base += class_counts[c];
            }
            const bool inline_pin_ends = (!copy_host && class_pair_end_out != nullptr && tsub_pin_dev_ok);
            if(inline_pin_ends) {
                for(int c = 0; c < classes; ++c) {h_offsets[c] = 0;}
            }
            Kokkos::parallel_scan("tsub_level_sorted_offsets", Kokkos::RangePolicy<>(exec, 0, rows + 1),
                KOKKOS_LAMBDA(int aa, int64_t &before, bool final) {
                    if(final) {
                        ordered_offsets[aa] = before;
                        if(inline_pin_ends) {
                            for(int c = 0; c < classes; ++c) {
                                if(aa == cre.v[c]) {h_offsets[c] = before;}
                            }
                        }
                    }
                    if(aa < rows) {before += degree[aa];}
                });
            if(copy_host) {
                Kokkos::deep_copy(exec,
                    Kokkos::View<int64_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unmanaged>(h_offsets, offset_count),
                    Kokkos::View<const int64_t *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged>(ordered_offsets, offset_count));
                Kokkos::deep_copy(exec,
                    Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unmanaged>(h_active, (size_t)rows),
                    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged>(ordered_active, (size_t)rows));
                exec.fence("tsub_level_publish_sorted_rows");
                if(gizmo_gpu_check_last_error("tsub_level_publish_sorted_rows", rows)) {return false;}
            } else if(class_pair_end_out) {
                if(!inline_pin_ends) {
                    Kokkos::parallel_for("tsub_level_sorted_class_ends", Kokkos::RangePolicy<>(exec, 0, classes),
                        KOKKOS_LAMBDA(const int c) {
                            degree[c] = ordered_offsets[cre.v[c]];
                        });
                    Kokkos::deep_copy(exec,
                        Kokkos::View<int64_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unmanaged>(h_offsets, (size_t)classes),
                        Kokkos::View<const int64_t *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged>(degree, (size_t)classes));
                }
                exec.fence("tsub_level_publish_sorted_ends");
                if(gizmo_gpu_check_last_error("tsub_level_publish_sorted_ends", rows)) {return false;}
            } else {
                if(gizmo_gpu_check_last_error("tsub_level_publish_sorted_dev", rows)) {return false;}
            }
        }
    } catch(...) {
        transport_level_gpu_error("transport level device row sort failed");
        return false;
    }
    if(copy_host) {
        memcpy(host_offsets, h_offsets, ((size_t)rows + 1) * sizeof(int64_t));
        memcpy(host_starts, h_offsets + rows + 1, (size_t)rows * sizeof(int64_t));
        memcpy(host_active, h_active, row_bytes);
        if(class_pair_end_out) {
            for(int c = 0; c < classes; ++c) {class_pair_end_out[c] = host_offsets[cre.v[c]];}
        }
    } else if(class_pair_end_out) {
        for(int c = 0; c < classes; ++c) {class_pair_end_out[c] = h_offsets[c];}
    }
    g_level_device.sorted_rows = true;
    return true;
}

int transport_level_gpu_needs(int n_cap, int *max_need, int *min_need, int load_dt_from_cellp)
{
    const int rows = g_level_device.rows, ngas = N_gas;
    const int ghost_base = g_level_device.ghost_base, nghost = g_level_device.ghosts;
    const int ghost_end = ghost_base + nghost;
    const int *active = g_level_device.active;
    const int *neighbors = g_level_device.neighbors;
    const int64_t *offsets = g_level_device.offsets;
    double *dt = g_level_device.dt;
    double *slot_tdt = g_level_device.slot_tdt;
    struct particle_data *p = P;
    const struct gas_cell_data *c = CellP;
    int *need = g_level_device.need;
    Kokkos::MinMax<int>::value_type minmax;
    minmax.min_val = INT_MAX;
    minmax.max_val = 1;
    try {
        if(load_dt_from_cellp) {GIZMO_GPU_ENSURE_ALL_FRESH();}
        Kokkos::DefaultExecutionSpace exec;
        if(slot_tdt) {
            Kokkos::parallel_for("tsub_level_gather_tdt", Kokkos::RangePolicy<>(exec, 0, ngas + nghost),
                KOKKOS_LAMBDA(int q) {
                    const int s = (q < ngas) ? q : ghost_base + q - ngas;
                    slot_tdt[q] = p[s].Type == 0 ? (double)c[s].Transport_Dt_Subcycle : 0.0;
                });
        }
        if(rows > 0) {
            Kokkos::parallel_reduce("tsub_level_need", Kokkos::RangePolicy<>(exec, 0, rows),
                KOKKOS_LAMBDA(int aa, Kokkos::MinMax<int>::value_type &mm) {
                    double dt_i, tdt;
                    if(load_dt_from_cellp) {
                        const int i = active[aa];
                        dt_i = get_particle_timestep_in_physical(i, p);
                        tdt = (double)c[i].Transport_Dt_Subcycle;
                        dt[aa] = dt_i;
                        dt[rows + aa] = tdt;
                    } else {
                        dt_i = dt[aa];
                        tdt = dt[rows + aa];
                    }
                    for(int64_t q = offsets[aa]; q < offsets[aa + 1]; q++) {
                        const int j = neighbors[q];
                        const double cj = slot_tdt
                            ? (j < ngas ? slot_tdt[j] : (j >= ghost_base && j < ghost_end ? slot_tdt[ngas + j - ghost_base] : 0.0))
                            : (p[j].Type == 0 ? (double)c[j].Transport_Dt_Subcycle : 0.0);
                        if(cj > 0.0) {tdt = DMIN(tdt, cj);}
                    }
                    const int n = transport_subcycle_need(dt_i, tdt, n_cap);
                    need[aa] = n;
                    if(n < mm.min_val) {mm.min_val = n;}
                    if(n > mm.max_val) {mm.max_val = n;}
                }, Kokkos::MinMax<int>(minmax));
        }
        g_transport_setup_pending = false;
        ghost_plan_device_recv_fenced();
    } catch(...) {return transport_level_gpu_error("transport level need reduction failed");}
    if(gizmo_gpu_check_last_error("tsub_level_need", rows)) {return 0;}
    *max_need = rows > 0 ? minmax.max_val : 1;
    if(min_need) {*min_need = rows > 0 ? minmax.min_val : INT_MAX;}
    return 1;
}

int transport_level_gpu_init_strides(int n_sub, int sentinel, int sweeps, int globally_uniform_stride,
                                     int uniform_ghost_stride, uint64_t active_bin_mask)
{
    const int rows = g_level_device.rows;
    const int64_t pairs = g_level_device.pairs;
    const int slots = g_level_device.slots;
    const int ghosts = g_level_device.ghosts;
    if(rows <= 0 || slots <= 0 || !g_level_device.active || !g_level_device.need) {return 0;}
    /* W77 gate proved tiny n_sub>1 non-uniform steps (rows<256) pay more in GPU smoothing/scan
     * launch latency than host smoothing (+3.29s M13 tsub_topo). When globally_uniform_stride
     * holds, 2:1 smoothing never runs at all (1 init kernel only), so warm slabs can stay on
     * device and eliminate LevelHost host_acq + 3 D2H fences without any O(slots) cold touch. */
    if(rows < 256 && !globally_uniform_stride) {return 0;}
    /* Preserve O(N_active) tiny-step discipline: never allocate or zero two O(slots)
     * stamp slabs on a tiny n_sub>1 step; decline cleanly to host smoothing instead. */
    if(rows < 2048 && pairs < 262144
       && (!g_substep_level_stride || !g_substep_level_stride_alt || g_substep_level_stride_cap < slots
           || g_substep_level_generation == 0 || g_substep_level_generation == UINT32_MAX)) {
        return 0;
    }

    int sends = 0;
    const int *dev_send_slots = ghost_get_send_home_idx_device(&sends);
    struct SendBorrowGuard {
        bool active = false;
        ~SendBorrowGuard() {if(active) {ghost_send_slots_borrow_end();}}
    } borrow_guard;
    if(dev_send_slots && !g_level_device.borrowed_send_slots) {
        ghost_send_slots_borrow_begin();
        borrow_guard.active = true;
    }
    const int *send_slots = dev_send_slots ? nullptr : ghost_get_send_home_idx(&sends);
    const size_t stride_bytes = (size_t)slots * sizeof(uint64_t);
    const size_t send_bytes = (sends > 0 && !dev_send_slots) ? ((size_t)sends * sizeof(int)) : 0;
    /* One extra device int lets smoothing append its scalar change vote to the
     * boundary export, so the pinned host result is filled by one D2H copy. */
    const size_t export_count = std::max((size_t)IMAX(rows + ghosts, sends) + 1, (size_t)32);
    const size_t export_bytes = export_count * sizeof(int);
    const size_t stride_scratch_bytes = export_bytes + send_bytes;
    const bool grow_strides = !g_substep_level_stride || !g_substep_level_stride_alt || g_substep_level_stride_cap < slots;
    const bool grow_stride_scratch = g_substep_level_stride_scratch_cap < stride_scratch_bytes;
    const size_t bytes = (grow_strides ? 2 * stride_bytes : 0)
        + (grow_stride_scratch ? stride_scratch_bytes : 0);
    /* g_substep_dev_pool_acquiring is already 1 from transport_level_gpu_begin(),
     * protecting g_substep_level_scratch (dt/need) from headroom trim. */
    if(bytes > 0 && !gizmo_device_has_room(bytes, 0.5)) {return 0;}
    if(grow_strides) {
        uint64_t *s0 = (uint64_t *)gizmo_gpu_alloc_device(stride_bytes, "tsub_level_slot_stride");
        uint64_t *s1 = s0 ? (uint64_t *)gizmo_gpu_alloc_device(stride_bytes, "tsub_level_slot_stride_alt") : nullptr;
        if(!s1) {
            if(s0) {gizmo_gpu_free_device_unfenced(s0);}
            return 0;
        }
        if(g_substep_level_stride) {gizmo_gpu_free_device_unfenced(g_substep_level_stride);}
        if(g_substep_level_stride_alt) {gizmo_gpu_free_device_unfenced(g_substep_level_stride_alt);}
        g_substep_level_stride = s0;
        g_substep_level_stride_alt = s1;
        g_substep_level_stride_cap = slots;
        g_substep_level_stride_cur = 0;
        g_substep_level_generation = 0;
    }
    if(grow_stride_scratch) {
        char *fresh = (char *)gizmo_gpu_alloc_device(stride_scratch_bytes, "tsub_level_stride_scratch");
        if(!fresh) {return 0;}
        if(g_substep_level_stride_scratch) {gizmo_gpu_free_device_unfenced(g_substep_level_stride_scratch);}
        g_substep_level_stride_scratch = fresh;
        g_substep_level_stride_scratch_cap = stride_scratch_bytes;
    }
    const size_t row_export_count = g_level_device.export_active_rows ? (size_t)rows * 2 + ghosts : 0;
    const size_t host_count = std::max(std::max(export_count, (size_t)sends + 1), row_export_count);
    if(!transport_level_reserve_host_result(host_count)) {return 0;}

    char *sptr = g_substep_level_stride_scratch;
    int *send_ptr = nullptr;
    if(sends > 0) {
        send_ptr = dev_send_slots ? const_cast<int *>(dev_send_slots) : (int *)sptr;
    }
    sptr += send_bytes;
    if(sends > 0 && !dev_send_slots) {
        if(!send_slots || !gizmo_gpu_copy_to_device_staged(send_ptr, send_slots, send_bytes)) {return 0;}
        g_transport_setup_pending = false;
        ghost_plan_device_recv_fenced();
    }
    if(borrow_guard.active) {
        g_level_device.borrowed_send_slots = true;
        borrow_guard.active = false;
    }
    g_level_device.sends = sends;
    g_level_device.send_slots = send_ptr;
    g_level_device.next_stride = export_bytes ? (int *)sptr : nullptr;
    g_level_device.halo = g_level_device.next_stride;
    g_level_device.host_result = g_substep_level_host_result;
    g_level_device.sweeps = sweeps;
    g_substep_level_stride_cur = 0;

    const bool reset_stamps = (++g_substep_level_generation == 0 || g_substep_level_generation == 1);
    if(g_substep_level_generation == 0) {g_substep_level_generation = 1;}
    g_level_device.stamp = (uint64_t)g_substep_level_generation << 32;

    const int *active = g_level_device.active, *need = g_level_device.need;
    uint64_t *strides = g_substep_level_stride;
    uint64_t *alternate = g_substep_level_stride_alt;
    const uint64_t stamp = g_level_device.stamp;
    const int gbase = g_level_device.ghost_base;
    const int n_part = NumPart;
    const int ng_init = (uniform_ghost_stride > 0 && ghosts > 0) ? ghosts : 0;
    const uint64_t tagged_uniform = stamp | (uint32_t)uniform_ghost_stride;
    const struct particle_data *p = P;
    try {
        g_level_device.stride_pending = true;
        Kokkos::DefaultExecutionSpace exec;
        if(reset_stamps) {
            using StampView = Kokkos::View<uint64_t *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            Kokkos::deep_copy(exec, StampView(g_substep_level_stride, (size_t)g_substep_level_stride_cap), uint64_t(0));
            Kokkos::deep_copy(exec, StampView(g_substep_level_stride_alt, (size_t)g_substep_level_stride_cap), uint64_t(0));
        }
        Kokkos::parallel_for("tsub_level_init_stride", Kokkos::RangePolicy<>(exec, 0, rows + ng_init), KOKKOS_LAMBDA(int q) {
            if(q < rows) {
                const int n = need[q];
                int stride = sentinel;
                if(n > 1) {
                    stride = 1;
                    while(2LL * stride * n <= n_sub) {stride <<= 1;}
                }
                strides[active[q]] = alternate[active[q]] = stamp | (uint32_t)stride;
            } else {
                const int s = gbase + (q - rows);
                if(s >= 0 && s < slots && s < n_part) {
                    const int tb = p[s].TimeBin;
                    const bool act = (p[s].Type == 0 && p[s].Mass > 0 && tb >= 0 && tb < TIMEBINS
                                      && (((active_bin_mask >> tb) & 1ULL) != 0ULL));
                    strides[s] = alternate[s] = act ? tagged_uniform : 0ULL;
                }
            }
        });
    } catch(...) {return transport_level_gpu_error("transport level stride initialization failed");}
    return 1;
}

int transport_level_stride_pack_device(const int *d_slots, char *d_buf, int n, size_t rb)
{
    if(rb != sizeof(int) || gizmo_gpu_default_space_is_host() != 0) {
        return 0;
    }
    /* Send-only ranks with zero local active gas rows have stride 0 on every local slot.
     * Keep their stride pack on device instead of bouncing to host ensure_host_slot_map,
     * while positive-row host-fallback ranks (gizmo_sym_num_active > 0) still return 0. */
    const bool zero_row_send_only = (!g_transport_level_gpu_active && gizmo_sym_num_active == 0);
    if(!zero_row_send_only
       && (!g_transport_level_gpu_active
           || !g_substep_level_stride
           || !g_substep_level_stride_alt
           || g_level_device.slots <= 0)) {
        return 0;
    }
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    int *dst_arr = reinterpret_cast<int *>(d_buf);
    try {
        Kokkos::DefaultExecutionSpace exec;
        if(zero_row_send_only) {
            Kokkos::parallel_for("tsub_stride_pack_zero_dev", Kokkos::RangePolicy<>(exec, 0, n),
                KOKKOS_LAMBDA(const int k) {
                    dst_arr[k] = 0;
                });
        } else {
            const uint64_t *strides = g_substep_level_stride_cur == 0
                ? g_substep_level_stride : g_substep_level_stride_alt;
            const uint64_t stamp_hi = g_level_device.stamp >> 32;
            const int span = g_level_device.slots;
            Kokkos::parallel_for("tsub_stride_pack_dev", Kokkos::RangePolicy<>(exec, 0, n),
                KOKKOS_LAMBDA(const int k) {
                    const int s = d_slots[k];
                    const uint64_t tagged = (s >= 0 && s < span) ? strides[s] : 0ULL;
                    dst_arr[k] = ((tagged >> 32) == stamp_hi) ? (int)(uint32_t)tagged : 0;
                });
        }
        if(ghost_pack_fence_deferred()) {
            if(tsub_check_launch_error_unfenced("tsub_stride_pack_dev", n)) {return -1;}
            ghost_pack_note_deferred_launch(transport_subcycle_pack_finish_deferred, n);
        } else {
            exec.fence("tsub_stride_pack_dev_fence");
            if(!zero_row_send_only) {g_level_device.stride_pending = false;}
            ghost_plan_device_recv_fenced();
            if(gizmo_gpu_check_last_error("tsub_stride_pack_dev", n, 0)) {return -1;}
        }
    } catch(...) {
        try { Kokkos::fence("tsub_stride_pack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_level_stride_pack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_level_stride_pack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}

int transport_level_stride_unpack_device(const int *d_slots, const char *d_buf, int n, size_t rb,
                                         const int *h_slots, int class_id)
{
    if(rb != sizeof(int)
       || !g_transport_level_gpu_active
       || !g_substep_level_stride
       || !g_substep_level_stride_alt
       || g_level_device.slots <= 0
       || gizmo_gpu_default_space_is_host() != 0) {
        return 0;
    }
    if(n == -2) {
        if(g_level_device.stride_pending) {
            hydro_substep_release_fence_checked("tsub_stride_unpack_drain", "transport_level_stride_unpack_device");
            g_level_device.stride_pending = false;
            ghost_plan_device_recv_fenced();
        }
        return 1;
    }
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    uint64_t *strides = g_substep_level_stride_cur == 0
        ? g_substep_level_stride : g_substep_level_stride_alt;
    uint64_t *strides_alt = g_substep_level_stride_cur == 0
        ? g_substep_level_stride_alt : g_substep_level_stride;
    const uint64_t stamp = g_level_device.stamp;
    const int span = g_level_device.slots;
    const int *src_arr = reinterpret_cast<const int *>(d_buf);
    try {
        Kokkos::DefaultExecutionSpace exec;
        Kokkos::parallel_for("tsub_stride_unpack_dev", Kokkos::RangePolicy<>(exec, 0, n),
            KOKKOS_LAMBDA(const int k) {
                const int s = d_slots[k];
                if(s >= 0 && s < span) {
                    const uint64_t value = stamp | (uint32_t)src_arr[k];
                    strides[s] = value;
                    strides_alt[s] = value;
                }
            });
        g_level_device.stride_pending = true;
        if(!h_slots && class_id < 0) {
            exec.fence("tsub_stride_unpack_dev_fence");
            g_level_device.stride_pending = false;
            ghost_plan_device_recv_fenced();
            if(gizmo_gpu_check_last_error("tsub_stride_unpack_dev", n, 0)) {return 1;}
        } else {
            if(tsub_check_launch_error_unfenced("tsub_stride_unpack_dev", n)) {return 1;}
        }
    } catch(...) {
        try { Kokkos::fence("tsub_stride_unpack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_level_stride_unpack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_level_stride_unpack_device: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    return 1;
}

int transport_level_gpu_export_strides(const int *slots, int *host_strides, bool all_rows, bool include_ghosts,
                                       int *exported_rows)
{
    const int n = all_rows ? g_level_device.rows : g_level_device.sends;
    const int ng = (all_rows && include_ghosts) ? g_level_device.ghosts : 0;
    const int gb = g_level_device.ghost_base;
    if(n == 0 && ng == 0) {return 1;}
    const bool export_rows = n > 0 && !slots && exported_rows && all_rows && g_level_device.export_active_rows;
    if(n > 0 && !slots && !export_rows) {
        gizmo_request_controlled_stop(90009004, "transport_level_gpu_export_strides: missing host slot list",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 0;
    }
    const int *d_slots = all_rows
        ? (g_level_device.sorted_rows ? g_substep_dev_active : g_level_device.active)
        : g_level_device.send_slots;
    int *out = g_level_device.next_stride;
    int *host = g_level_device.host_result;
    const uint64_t *strides = g_substep_level_stride_cur == 0
        ? g_substep_level_stride : g_substep_level_stride_alt;
    const uint64_t stamp = g_level_device.stamp;
    const int span = g_level_device.slots;
    using Host = Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using Device = Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    try {
        Kokkos::DefaultExecutionSpace exec;
        Kokkos::parallel_for("tsub_level_gather_stride", Kokkos::RangePolicy<>(exec, 0, n + ng),
            KOKKOS_LAMBDA(int q) {
                const int j = q < n ? d_slots[q] : gb + q - n;
                const uint64_t tagged = (j >= 0 && j < span) ? strides[j] : 0;
                out[q] = (tagged >> 32) == (stamp >> 32) ? (uint32_t)tagged : 0;
            });
        Kokkos::deep_copy(exec, Host(host, (size_t)(n + ng)), Device(out, (size_t)(n + ng)));
        if(export_rows) {
            /* Keep the host schedule's row order in the existing stride
             * publication. Both copies complete at the same fence. */
            Kokkos::deep_copy(exec, Host(host + n + ng, (size_t)n), Device(d_slots, (size_t)n));
        }
        exec.fence("tsub_level_publish_stride");
        g_level_device.stride_pending = false;
        ghost_plan_device_recv_fenced();
    } catch(...) {return transport_level_gpu_error("transport level stride export failed");}
    if(export_rows) {
        memcpy(exported_rows, host + n + ng, (size_t)n * sizeof(int));
        slots = exported_rows;
    }
    if(n > 0) {
        /* Export provenance can repeat a sending slot once per peer. */
        for(int q = 0; q < n; q++) {
            if(slots[q] >= 0 && slots[q] < span) {host_strides[slots[q]] = host[q];}
        }
    }
    if(ng > 0) {
        for(int q = 0; q < ng; q++) {
            const int j = gb + q;
            if(j >= 0 && j < span) {host_strides[j] = host[n + q];}
        }
    }
    return 1;
}

void transport_level_gpu_record_last_subcycle_work(int n_sub, int sentinel, int n_gas, bool uniform_all)
{
    if(g_level_device.rows <= 0 || n_sub <= 1 || !g_level_device.active || g_level_device.slots <= 0 || n_gas <= 0) {return;}
    const uint64_t *d_tagged_strides = nullptr;
    if(!uniform_all) {
        d_tagged_strides = (g_substep_level_stride_cur == 0) ? g_substep_level_stride : g_substep_level_stride_alt;
        if(!d_tagged_strides) {return;}
    }
    const int *d_active = g_level_device.active;
    const uint64_t tag_hi = g_level_device.stamp >> 32;
    const int stride_span = g_level_device.slots;
    const int rows = g_level_device.rows;
    struct LastSubWorkWriteGuard {
        particle_arena::DevicePhase phase;
        LastSubWorkWriteGuard()
            : phase(particle_arena::device_begin(0, particle_arena::fields(particle_arena::FG_TIMEBIN),
                                                 "tsub_last_subcycle_work")) {}
        ~LastSubWorkWriteGuard() {particle_arena::device_end(phase);}
    };
    try {
        LastSubWorkWriteGuard arena_guard;
        struct gas_cell_data *cp = arena_guard.phase.cell;
        Kokkos::DefaultExecutionSpace exec;
        Kokkos::parallel_for("tsub_last_subcycle_work", Kokkos::RangePolicy<>(exec, 0, rows),
            KOKKOS_LAMBDA(const int aa) {
                const int i = d_active[aa];
                if(i < 0 || i >= n_gas) {return;}
                int obs = n_sub - 1;
                if(d_tagged_strides) {
                    if(i >= stride_span) {return;}
                    const uint64_t tagged = d_tagged_strides[i];
                    const int ks = ((tagged >> 32) == tag_hi) ? (int)(uint32_t)tagged : 0;
                    obs = (ks > 0 && ks < sentinel) ? ((n_sub + ks - 1) / ks - 1) : 0;
                }
                cp[i].LastSubcycleWork = transport_subcycle_ema_update(cp[i].LastSubcycleWork, obs);
            });
        g_level_device.stride_pending = true;
    } catch(...) {
        (void)transport_level_gpu_error("tsub last-subcycle-work launch failed");
    }
}

int transport_level_gpu_smooth(int *host_strides, const int *send_slots, int *changed,
                               bool import_host_ghosts, bool export_host_sends,
                               int sched_n_classes = 0, int sched_sentinel = 0,
                               struct TransportLevelScheduleSummary *sched_out = nullptr,
                               int *sched_valid_out = nullptr)
{
    if(sched_valid_out) {*sched_valid_out = 0;}
    const int rows = g_level_device.rows, ng = g_level_device.ghosts, gb = g_level_device.ghost_base;
    const int sends = g_level_device.sends;
    const int *active = g_level_device.active, *neighbors = g_level_device.neighbors;
    const int *d_send_slots = g_level_device.send_slots;
    const int64_t *offsets = g_level_device.offsets;
    int *halo = g_level_device.halo;
    int *host = g_level_device.host_result, *flags = g_level_device.need + rows;
    uint64_t *strides = g_substep_level_stride_cur == 0
        ? g_substep_level_stride : g_substep_level_stride_alt;
    const uint64_t stamp = g_level_device.stamp;
    const int span = g_level_device.slots;
    const bool want_fused_sched = (!export_host_sends && sched_out != nullptr
                                   && sched_n_classes > 0 && sched_n_classes <= 16
                                   && sched_sentinel > 0 && rows > 0 && halo != nullptr && host != nullptr);
    using Host = Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using Device = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using DeviceScalar = Kokkos::View<int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    try {
        Kokkos::DefaultExecutionSpace exec;
        g_level_device.stride_pending = true;
        if(import_host_ghosts && ng > 0) {
            memcpy(host, host_strides + gb, (size_t)ng * sizeof(int));
            Kokkos::deep_copy(exec, Device(halo, (size_t)ng), Host(host, (size_t)ng));
            uint64_t *strides_alt = g_substep_level_stride_cur == 0
                ? g_substep_level_stride_alt : g_substep_level_stride;
            Kokkos::parallel_for("tsub_level_import_stride", Kokkos::RangePolicy<>(exec, 0, ng),
                KOKKOS_LAMBDA(int q) {
                    const uint64_t value = stamp | (uint32_t)halo[q];
                    strides[gb + q] = value;
                    strides_alt[gb + q] = value;
                });
        }
        /* A constraint propagated along d edges is at least 2^d. Once
         * 2^d reaches the sentinel, longer paths cannot lower any stride.
         * Two device flags let later sweeps skip scanning pairs after local
         * convergence. The first flag is also the rank's MPI change vote. */
        const int *previous = nullptr;
        for(int iter = 0; iter < g_level_device.sweeps; iter++) {
            int *current = flags + (iter == 0 ? 0 : 1 + iter % 2);
            const int *prior = previous;
            DeviceScalar changed_count(current);
            uint64_t *src = strides;
            uint64_t *dst = g_substep_level_stride_cur == 0
                ? g_substep_level_stride_alt : g_substep_level_stride;
            Kokkos::parallel_reduce("tsub_level_stride_min", Kokkos::RangePolicy<>(exec, 0, rows),
                KOKKOS_LAMBDA(int aa, int &count) {
                    if(prior && *prior == 0) {dst[active[aa]] = src[active[aa]]; return;}
                    const int cur = (uint32_t)src[active[aa]];
                    int stride = cur;
                    for(int64_t q = offsets[aa]; q < offsets[aa + 1]; q++) {
                        const int j = neighbors[q];
                        const uint64_t tagged = (j >= 0 && j < span) ? src[j] : 0;
                        const int k = (tagged >> 32) == (stamp >> 32) ? (uint32_t)tagged : 0;
                        if(k > 0 && stride > 2LL * k) {stride = 2 * k;}
                    }
                    dst[active[aa]] = stamp | (uint32_t)stride;
                    count += (stride != cur);
                }, changed_count);
            g_substep_level_stride_cur = 1 - g_substep_level_stride_cur;
            strides = g_substep_level_stride_cur == 0
                ? g_substep_level_stride : g_substep_level_stride_alt;
            previous = current;
        }
        if(export_host_sends && sends > 0) {
            Kokkos::parallel_for("tsub_level_gather_boundary_stride", Kokkos::RangePolicy<>(exec, 0, sends),
                KOKKOS_LAMBDA(int q) {
                    const int j = d_send_slots[q];
                    const uint64_t tagged = (j >= 0 && j < span) ? strides[j] : 0;
                    halo[q + 1] = (tagged >> 32) == (stamp >> 32) ? (uint32_t)tagged : 0;
                });
        } else if(want_fused_sched) {
            /* Compute schedule summary asynchronously into device halo[1..18] so the
             * existing boundary D2H + fence returns both the change vote and summary. */
            const uint32_t stamp_gen = (uint32_t)(stamp >> 32);
            auto *d_sched = reinterpret_cast<TransportLevelSchedVal *>(halo + 1);
            TransportLevelSchedReducerDev dev_reducer(d_sched, sched_sentinel);
            Kokkos::parallel_reduce("tsub_level_sched_summary_fused", Kokkos::RangePolicy<>(exec, 0, rows),
                KOKKOS_LAMBDA(const int aa, TransportLevelSchedVal &v) {
                    if(*flags != 0) {return;}
                    const int i = active[aa];
                    const uint64_t tc = (i >= 0 && i < span) ? strides[i] : 0ULL;
                    const int ks = ((uint32_t)(tc >> 32) == stamp_gen) ? (int)(uint32_t)tc : 0;
                    if(ks < v.kmin) {v.kmin = ks;}
                    int cu = 0, s = ks;
                    while(s > 1) {s >>= 1; ++cu;}
                    const int cc = (cu < sched_n_classes) ? cu : (sched_n_classes - 1);
                    v.cnt[cc] += 1;
                    if(aa > 0) {
                        const int ip = active[aa - 1];
                        const uint64_t tp = (ip >= 0 && ip < span) ? strides[ip] : 0ULL;
                        const int kp = ((uint32_t)(tp >> 32) == stamp_gen) ? (int)(uint32_t)tp : 0;
                        int cpu = 0, sp = kp;
                        while(sp > 1) {sp >>= 1; ++cpu;}
                        if(cu < cpu) {v.unsorted = 1;}
                    }
                }, dev_reducer);
        }
        /* flags and halo are device-resident scratch. Put the scalar vote before
         * the optional boundary values or fused summary and perform one contiguous pinned D2H. */
        Kokkos::deep_copy(exec, Device(halo, 1), Device(flags, 1));
        const size_t host_result_count = export_host_sends
            ? (size_t)sends + 1
            : (want_fused_sched ? (size_t)(1 + 18) : (size_t)1);
        Kokkos::deep_copy(exec, Host(host, host_result_count), Device(halo, host_result_count));
        exec.fence("tsub_level_smooth_boundary");
        g_level_device.stride_pending = false;
        ghost_plan_device_recv_fenced();
    } catch(...) {return transport_level_gpu_error("transport level stride smoothing failed");}
    if(gizmo_gpu_check_last_error("tsub_level_stride_min", rows)) {return 0;}
    *changed = (host[0] != 0);
    if(export_host_sends && *changed) {
        for(int q = 0; q < sends; q++) {
            if(send_slots[q] >= 0 && send_slots[q] < span) {host_strides[send_slots[q]] = host[q + 1];}
        }
    } else if(want_fused_sched && !(*changed)) {
        TransportLevelSchedVal res{};
        memcpy(&res, host + 1, sizeof(res));
        if(res.kmin > 0) {
            for(int c = 0; c < 16; ++c) {sched_out->class_counts[c] = (c < sched_n_classes) ? res.cnt[c] : 0;}
            sched_out->k_min_local = res.kmin;
            sched_out->is_unsorted = res.unsorted;
            if(sched_valid_out) {*sched_valid_out = 1;}
        }
    }
    return 1;
}
#endif /* TRANSPORT_SUBCYCLE_CELL_LEVELS */
#else
extern "C" int hydro_substep_dev_pool_trim_if_idle(void)
{
    if(g_hydro_eval_wk_in_use != 0 || (!g_hydro_eval_wk_dev && !g_hydro_eval_wk_pin)) {return 0;}
    try {
        Kokkos::fence("hydro_eval_wk_trim");
    } catch(...) {
        try { Kokkos::fence("hydro_eval_wk_trim_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009004,
                "hydro_substep_dev_pool_trim_if_idle: wakeup trim recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009004,
            "hydro_substep_dev_pool_trim_if_idle: wakeup trim fence failed",
            __FILE__, __LINE__, __FUNCTION__);
        return 0;
    }
    hydro_eval_wk_free_unfenced();
    return 1;
}
#endif /* TRANSPORT_SUBCYCLE */

int transport_subcycle_note_deferred_pack_fenced(void)
{
#ifdef TRANSPORT_SUBCYCLE
    g_transport_setup_pending = false;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    g_level_device.stride_pending = false;
#endif
#endif
    return gizmo_gpu_check_last_error("tsub_deferred_pack_fence", 0, 0) ? 0 : 1;
}

extern "C" int gizmo_gpu_fill_iota(int *d_out, int n, int base, bool fence)
{
    if(n <= 0 || !d_out) {return 1;}
    if(gizmo_gpu_default_space_is_host() != 0) {
        for(int k = 0; k < n; k++) {d_out[k] = base + k;}
        return 1;
    }
    try {
        Kokkos::parallel_for("gizmo_gpu_fill_iota", Kokkos::RangePolicy<>(0, n),
            KOKKOS_LAMBDA(const int k) {
                d_out[k] = base + k;
            });
        if(fence) {Kokkos::fence("gizmo_gpu_fill_iota_fence");}
        if(gizmo_gpu_check_last_error("gizmo_gpu_fill_iota", n, 0)) {return 0;}
    } catch(...) {
        try { Kokkos::fence("gizmo_gpu_fill_iota_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "gizmo_gpu_fill_iota: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
    return 1;
}

extern "C" int gizmo_gpu_send_list_any_behind(const int *home_idx, int n_slots, integertime t_now, int *any_behind_out)
{
    if(gizmo_particle_storage_is_device_resident() == 0
       || !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, n_slots)
       || n_slots <= 0 || !home_idx || !any_behind_out) {
        return 0;
    }
    const size_t idx_b = (size_t)n_slots * sizeof(int);
    if(!gizmo_device_has_room(idx_b, 0.5)) {return 0;}
    int *d_idx = (int *) gizmo_gpu_alloc_device(idx_b, "gx_cert_idx");
    if(!d_idx) {return 0;}
    bool ok = gizmo_gpu_copy_to_device_staged(d_idx, home_idx, idx_b) != 0;
    int any_beh = 0;
    if(ok) {
        try {
            const struct particle_data *P_d = P;
            const int num_part_k = NumPart;
            const integertime t_k = t_now;
            Kokkos::parallel_reduce("gx_send_list_any_behind", Kokkos::RangePolicy<>(0, n_slots),
                KOKKOS_LAMBDA(const int k, int &l_beh) {
                    const int j = d_idx[k];
                    if(j >= 0 && j < num_part_k && P_d[j].Ti_current != t_k) {l_beh |= 1;}
                }, Kokkos::BOr<int>(any_beh));
            if(gizmo_gpu_check_last_error("gx_send_list_any_behind", n_slots, 0)) {ok = false;}
        } catch(...) {
            try { Kokkos::fence("gx_send_list_any_behind_recover"); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "gizmo_gpu_send_list_any_behind: recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            ok = false;
        }
    }
    gizmo_gpu_free_device_unfenced(d_idx);
    if(ok) {*any_behind_out = any_beh;}
    return ok ? 1 : 0;
}

extern "C" int gizmo_gpu_classify_corridor_slots(const int *send_home_idx, int send_count,
                                                 int num_local, int num_ghosts,
                                                 unsigned char *send_cls_out, unsigned char *recv_cls_out,
                                                 int *bad_out)
{
    const int sc = (send_count > 0) ? send_count : 0;
    const int rc = (num_ghosts > 0) ? num_ghosts : 0;
    const int64_t n_tot64 = (int64_t)sc + (int64_t)rc;
    if(gizmo_particle_storage_is_device_resident() == 0
       || n_tot64 <= 0 || n_tot64 > (int64_t)INT_MAX
       || !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (int)n_tot64)
       || !bad_out || (sc > 0 && (!send_home_idx || !send_cls_out))
       || (rc > 0 && !recv_cls_out)) {
        return 0;
    }
    const int n_tot = (int)n_tot64;
    static_assert(TIMEBINS <= 64, "TimeBinActive bitmask requires TIMEBINS <= 64");
    uint64_t tb_active_mask = 0ULL;
    for(int b = 0; b < TIMEBINS; b++) {
        if(TimeBinActive[b]) {tb_active_mask |= (1ULL << b);}
    }
    const size_t sidx_b = (sc > 0) ? ((size_t)sc * sizeof(int)) : 0;
    const size_t cls_b  = (size_t)n_tot * sizeof(unsigned char);
    if(!gizmo_device_has_room(sidx_b + cls_b, 0.5)) {return 0;}
    int *d_sidx = (sc > 0) ? (int *) gizmo_gpu_alloc_device(sidx_b, "gx_corr_sidx") : nullptr;
    unsigned char *d_cls = (unsigned char *) gizmo_gpu_alloc_device(cls_b, "gx_corr_cls");
    if((sc > 0 && !d_sidx) || !d_cls) {
        if(d_cls)  {gizmo_gpu_free_device_unfenced(d_cls);}
        if(d_sidx) {gizmo_gpu_free_device_unfenced(d_sidx);}
        return 0;
    }
    bool ok = true;
    if(sc > 0 && !gizmo_gpu_copy_to_device_staged(d_sidx, send_home_idx, sidx_b)) {ok = false;}
    int any_bad = 0;
    if(ok) {
        try {
            const struct particle_data *P_d = P;
            const int num_local_k = num_local;
            const int npart_tot_k = NumPart;
            const uint64_t tb_mask = tb_active_mask;
            Kokkos::parallel_reduce("gx_corridor_classify_slots", Kokkos::RangePolicy<>(0, n_tot),
                KOKKOS_LAMBDA(const int q, int &l_bad) {
                    if(q < sc) {
                        const int j = d_sidx[q];
                        if(j < 0 || j >= num_local_k) {d_cls[q] = (unsigned char)255; l_bad |= 1; return;}
                        if(P_d[j].Type != 0) {d_cls[q] = (unsigned char)2; return;}
                        const int tb = (int)P_d[j].TimeBin;
                        if(tb < 0 || tb >= TIMEBINS) {d_cls[q] = (unsigned char)255; l_bad |= 1; return;}
                        d_cls[q] = (((tb_mask >> tb) & 1ULL) != 0ULL) ? (unsigned char)0 : (unsigned char)1;
                    } else {
                        const int g = num_local_k + (q - sc);
                        if(g < 0 || g >= npart_tot_k) {d_cls[q] = (unsigned char)255; l_bad |= 1; return;}
                        if(P_d[g].Type != 0) {d_cls[q] = (unsigned char)2; return;}
                        const int tb = (int)P_d[g].TimeBin;
                        if(tb < 0 || tb >= TIMEBINS) {d_cls[q] = (unsigned char)255; l_bad |= 1; return;}
                        d_cls[q] = (((tb_mask >> tb) & 1ULL) != 0ULL) ? (unsigned char)0 : (unsigned char)1;
                    }
                }, Kokkos::BOr<int>(any_bad));
            if(gizmo_gpu_check_last_error("gx_corridor_classify_slots", n_tot, 0)) {ok = false;}
        } catch(...) {
            try { Kokkos::fence("gx_corridor_classify_recover"); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "gizmo_gpu_classify_corridor_slots: recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            ok = false;
        }
    }
    if(ok && sc > 0 && !gizmo_gpu_copy_from_device_staged(send_cls_out, d_cls, (size_t)sc)) {ok = false;}
    if(ok && rc > 0 && !gizmo_gpu_copy_from_device_staged(recv_cls_out, d_cls + sc, (size_t)rc)) {ok = false;}
    gizmo_gpu_free_device_unfenced(d_cls);
    if(d_sidx) {gizmo_gpu_free_device_unfenced(d_sidx);}
    if(ok) {*bad_out = any_bad;}
    return ok ? 1 : 0;
}

static KOKKOS_INLINE_FUNCTION int gx_query_nonfinite_dev(double v)
{
    unsigned long long b = 0;
    memcpy(&b, &v, sizeof(b));
    return (((b >> 52) & 0x7ffULL) == 0x7ffULL) ? 1 : 0;
}

namespace {
struct GxQbuildDevPool {
    int *d_act = nullptr;
    size_t act_cap = 0;
    int *d_pos = nullptr;
    size_t pos_cap = 0;
    struct gx_query_t *d_q = nullptr;
    size_t q_cap = 0;
    struct GxTopFilterNode *d_top = nullptr;
    size_t top_cap = 0;
    int in_use = 0;
    int closed = 0;
};
static GxQbuildDevPool g_gx_qbuild_pool;

static void gx_qbuild_pool_free_unfenced(void)
{
    if(g_gx_qbuild_pool.d_top) {gizmo_gpu_free_device_unfenced(g_gx_qbuild_pool.d_top); g_gx_qbuild_pool.d_top = nullptr; g_gx_qbuild_pool.top_cap = 0;}
    if(g_gx_qbuild_pool.d_q)   {gizmo_gpu_free_device_unfenced(g_gx_qbuild_pool.d_q);   g_gx_qbuild_pool.d_q = nullptr;   g_gx_qbuild_pool.q_cap = 0;}
    if(g_gx_qbuild_pool.d_pos) {gizmo_gpu_free_device_unfenced(g_gx_qbuild_pool.d_pos); g_gx_qbuild_pool.d_pos = nullptr; g_gx_qbuild_pool.pos_cap = 0;}
    if(g_gx_qbuild_pool.d_act) {gizmo_gpu_free_device_unfenced(g_gx_qbuild_pool.d_act); g_gx_qbuild_pool.d_act = nullptr; g_gx_qbuild_pool.act_cap = 0;}
}
} /* anonymous namespace */

extern "C" int gx_qbuild_pool_trim_if_idle(void)
{
    if(g_gx_qbuild_pool.in_use) {return 0;}
    if(!g_gx_qbuild_pool.d_act && !g_gx_qbuild_pool.d_pos && !g_gx_qbuild_pool.d_q && !g_gx_qbuild_pool.d_top) {return 0;}
    try { Kokkos::DefaultExecutionSpace().fence("gx_qbuild_pool_trim"); }
    catch(...) { return 0; }
    gx_qbuild_pool_free_unfenced();
    return 1;
}

extern "C" void gx_qbuild_pool_release(void)
{
    g_gx_qbuild_pool.closed = 1;
    gx_qbuild_pool_free_unfenced();
}

static KOKKOS_INLINE_FUNCTION struct gx_query_t gx_query_make_dev(const struct particle_data &p, double sf)
{
    struct gx_query_t rec;
    rec.pos[0] = (double)p.Pos[0];
    rec.pos[1] = (double)p.Pos[1];
    rec.pos[2] = (double)p.Pos[2];
    rec.h      = (double)p.KernelRadius * sf;
    rec.type   = (int)p.Type;
    rec._pad   = 0;
    return rec;
}

extern "C" int gizmo_gpu_build_queries_from_active(const int *active_list, int n_act,
                                                   unsigned int request_mask, double safety_factor,
                                                   struct gx_query_t **queries_out, int *n_queries_out,
                                                   int *q_bad_out, bool active_on_device,
                                                   const struct GxTopFilterNode *top_nodes, int n_top_nodes,
                                                   double srm_root_half_len)
{
    if(gizmo_particle_storage_device_reads_in_place() == 0
       || gizmo_gpu_default_space_is_host() != 0
       || n_act <= 0 || !active_list || !queries_out || !n_queries_out || !q_bad_out
       || (!active_on_device && !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long)n_act))) {
        return 0;
    }
    /* Up to gx_qbuild_single_pass_rows rows, one launch selects and writes the queries: the scan's final
     * pass stores each passing row at its rank in an n_act-sized buffer (an upper bound on the count).
     * Above it, the scan records only each row's 4-byte rank and the queries are written into a buffer
     * sized to the count, so a sparse mask on a large rank never reserves 40 B per active row. The
     * finiteness check runs on the host copy, so no reduction launch is needed. */
    if(g_gx_qbuild_pool.closed || g_gx_qbuild_pool.in_use) {return 0;}
    struct QueryPoolLease {
        QueryPoolLease() {g_gx_qbuild_pool.in_use = 1;}
        ~QueryPoolLease() {g_gx_qbuild_pool.in_use = 0;}
    } lease;
    constexpr int gx_qbuild_single_pass_rows = 4096;
    const bool single_pass = n_act <= gx_qbuild_single_pass_rows;
    auto grow = [](auto *&ptr, size_t &cap, size_t count, const char *label) {
        using Value = typename std::remove_reference<decltype(*ptr)>::type;
        if(count <= cap) {return true;}
        const size_t bytes = count * sizeof(Value);
        if(!gizmo_device_has_room(bytes, 0.5)) {return false;}
        auto *next = static_cast<Value *>(gizmo_gpu_alloc_device(bytes, label));
        if(!next) {return false;}
        if(ptr) {gizmo_gpu_free_device_unfenced(ptr);}
        ptr = next;
        cap = count;
        return true;
    };
    auto &pool = g_gx_qbuild_pool;
    if((!active_on_device && !grow(pool.d_act, pool.act_cap, n_act, "gx_qbuild_act"))
       || (single_pass && !grow(pool.d_q, pool.q_cap, n_act, "gx_qbuild_out"))
       || (!single_pass && !grow(pool.d_pos, pool.pos_cap, n_act, "gx_qbuild_pos"))) {return 0;}
    const int *d_act = active_on_device ? active_list : pool.d_act;
    struct gx_query_t *d_q = single_pass ? pool.d_q : nullptr;
    int *d_pos = single_pass ? nullptr : pool.d_pos;
    bool ok = active_on_device || gizmo_gpu_copy_to_device_staged(pool.d_act, active_list, (size_t)n_act * sizeof(int)) != 0;
    const GxTopFilterNode *d_top_ptr = nullptr;
    if(ok && top_nodes && n_top_nodes > 0
       && grow(pool.d_top, pool.top_cap, n_top_nodes, "gx_qbuild_top")
       && gizmo_gpu_copy_to_device_staged(pool.d_top, top_nodes, (size_t)n_top_nodes * sizeof(*top_nodes))) {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        d_top_ptr = pool.d_top;
    }
    int n_q = 0;
    const struct particle_data *P_d = P;
    const int num_part_k = NumPart;
    const unsigned int req_mask = request_mask;
    const double sf = safety_factor;
    const double srm_root_lim = srm_root_half_len * (1.0 - 1.e-9);
    if(ok) {
        try {
            Kokkos::parallel_scan("gx_query_build_active", Kokkos::RangePolicy<>(0, n_act),
                KOKKOS_LAMBDA(const int k, int &update, const bool final_pass) {
                    const int i = d_act[k];
                    int pass = 0;
                    if(i >= 0 && i < num_part_k && P_d[i].Mass > 0) {
                        const int pt = (int)P_d[i].Type;
                        if(pt >= 0 && pt < 6 && ((req_mask & (1u << (unsigned)pt)) != 0u)) {
                            if(d_top_ptr == nullptr) {
                                pass = 1;
                            } else {
                                const double px = (double)P_d[i].Pos[0];
                                const double py = (double)P_d[i].Pos[1];
                                const double pz = (double)P_d[i].Pos[2];
                                const double hq = (double)P_d[i].KernelRadius * sf;
                                if(gx_query_nonfinite_dev(px) || gx_query_nonfinite_dev(py)
                                   || gx_query_nonfinite_dev(pz) || gx_query_nonfinite_dev(hq)) {
                                    pass = 1;
                                } else {
                                    if(srm_root_lim > 0.0) {
                                        const GxTopFilterNode &root = d_top_ptr[0];
                                        // Use the build cube in unwrapped coordinates. Outside it the
                                        // canonical leaf lookup may clamp, so leave discovery to the sender.
                                        pass = hq < 0.0 || fabs(px - root.center[0]) >= srm_root_lim
                                            || fabs(py - root.center[1]) >= srm_root_lim
                                            || fabs(pz - root.center[2]) >= srm_root_lim;
                                    }
                                    bool certified_own_leaf = false;
                                    int no = pass ? -1 : 0;
                                    while(no >= 0) {
                                        const GxTopFilterNode &nd = d_top_ptr[no];
                                        Vec3<double> dv = {{px - nd.center[0], py - nd.center[1], pz - nd.center[2]}};
                                        if(nd.is_remote < 0) {
                                            const double half = 0.5 * nd.len;
                                            certified_own_leaf |= fabs(dv[0]) < half && fabs(dv[1]) < half
                                                               && fabs(dv[2]) < half;
                                            no = nd.sibling;
                                            continue;
                                        }
                                        const double ro = (nd.sym_h > hq) ? nd.sym_h : hq;
                                        const double hb = 0.5 * nd.len + ro + 1.0e-12 * (nd.len + ro);
                                        nearest_xyz(dv);
#ifdef BOX_PERIODIC
                                        if(srm_root_lim > 0.0) {
#if !defined(BOX_REFLECT_X) && !defined(BOX_OUTFLOW_X)
                                            if(fabs(dv[0]) > boxHalf_X) {dv[0] -= boxSize_X * nearbyint(dv[0] / boxSize_X);}
#endif
#if !defined(BOX_REFLECT_Y) && !defined(BOX_OUTFLOW_Y)
                                            if(fabs(dv[1]) > boxHalf_Y) {dv[1] -= boxSize_Y * nearbyint(dv[1] / boxSize_Y);}
#endif
#if !defined(BOX_REFLECT_Z) && !defined(BOX_OUTFLOW_Z)
                                            if(fabs(dv[2]) > boxHalf_Z) {dv[2] -= boxSize_Z * nearbyint(dv[2] / boxSize_Z);}
#endif
                                        }
#endif
                                        if(fabs(dv[0]) <= hb && fabs(dv[1]) <= hb && fabs(dv[2]) <= hb) {
                                            if(nd.is_remote > 0) {pass = 1; break;}
                                            no = nd.nextnode;
                                        } else {
                                            no = nd.sibling;
                                        }
                                    }
                                    if(srm_root_lim > 0.0 && !certified_own_leaf) {pass = 1;}
                                }
                            }
                        }
                    }
                    if(final_pass) {
                        if(d_pos) {d_pos[k] = pass ? update : -1;}
                        else if(pass) {d_q[update] = gx_query_make_dev(P_d[i], sf);}
                    }
                    update += pass;
                }, n_q);
            if(gizmo_gpu_check_last_error("gx_query_build_active", n_act, 0)) {ok = false;}
            if(ok && d_pos && n_q > 0) {
                /* Count-first: the queries buffer is sized to the count the scan returned. */
                if(!grow(pool.d_q, pool.q_cap, n_q, "gx_qbuild_out")) {ok = false;}
                else {
                    struct gx_query_t *q_out = d_q = pool.d_q;
                    Kokkos::parallel_for("gx_query_fill_active", Kokkos::RangePolicy<>(0, n_act),
                        KOKKOS_LAMBDA(const int k) {
                            const int q = d_pos[k];
                            if(q >= 0) {q_out[q] = gx_query_make_dev(P_d[d_act[k]], sf);}
                        });
                    if(gizmo_gpu_check_last_error("gx_query_fill_active", n_act, 0)) {ok = false;}
                }
            }
        } catch(...) {
            try { Kokkos::fence("gx_query_build_recover"); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "gizmo_gpu_build_queries_from_active: scan recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            ok = false;
        }
    }
    struct gx_query_t *h_q = ok ? (struct gx_query_t *) malloc((size_t)(n_q > 0 ? n_q : 1) * sizeof(struct gx_query_t))
                                : nullptr;
    if(h_q && n_q > 0 && !gizmo_gpu_copy_from_device_staged(h_q, d_q, (size_t)n_q * sizeof(struct gx_query_t))) {
        free(h_q);
        h_q = nullptr;
    }
    if(!h_q) {
        try {Kokkos::fence("gx_query_pool_recover");}
        catch(...) {gizmo_fatal_hard_exit_reviewed(90009003, "query pool recovery fence failed", __FILE__, __LINE__, __FUNCTION__);}
    }
    if(!h_q) {return 0;}
    int q_bad = -1;
    for(int q = 0; q < n_q; q++) {
        if(gx_query_nonfinite_dev(h_q[q].pos[0]) || gx_query_nonfinite_dev(h_q[q].pos[1])
           || gx_query_nonfinite_dev(h_q[q].pos[2]) || gx_query_nonfinite_dev(h_q[q].h)) {
            q_bad = q;
            break;
        }
    }
    *queries_out = h_q;
    *n_queries_out = n_q;
    *q_bad_out = q_bad;
    return 1;
}

static int g_hydro_eval_last_call_had_wakeup = 1;
static const std::string g_hydro_eval_all_recover_lbl("hydro_eval_all_recover");

int hydro_evaluate_gpu_last_call_had_wakeup(void) {return g_hydro_eval_last_call_had_wakeup;}

static void hydro_copy_csr_neighbors(int *dst, const int *src, const int64_t *offsets,
                                     const int64_t *pair_starts, int rows, int64_t pairs)
{
    if(!pair_starts) {
        if(pairs > 0) {memcpy(dst, src, (size_t)pairs * sizeof(int));}
        return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, rows))
#endif
    for(int aa = 0; aa < rows; aa++) {
        const int64_t len = offsets[aa + 1] - offsets[aa];
        if(len > 0) {memcpy(dst + offsets[aa], src + pair_starts[aa], (size_t)len * sizeof(int));}
    }
}

#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
using TransportFluxExec = Kokkos::DefaultExecutionSpace;
#ifdef __HIPCC__
using TransportFluxTeamPolicy = Kokkos::TeamPolicy<TransportFluxExec, Kokkos::LaunchBounds<256, 2>>;
#else
using TransportFluxTeamPolicy = Kokkos::TeamPolicy<TransportFluxExec>;
#endif
using TransportFluxTeam = TransportFluxTeamPolicy::member_type;
static constexpr int transport_flux_team_size = 32;

struct TransportFluxFaceLocal {
    SymmetricTensor2<MyDouble> NV_T;
};

struct TransportPairFlux {
    transport_substep_out flux;
    int wakeup;
};
static constexpr size_t transport_flux_scratch_bytes = (transport_flux_team_size + 1) * sizeof(TransportPairFlux);

struct TransportFluxRow {
    const TransportFluxTeam *team;
    TransportPairFlux *scratch;

    KOKKOS_INLINE_FUNCTION int lane() const {return team ? team->team_rank() : 0;}
    KOKKOS_INLINE_FUNCTION int width() const {return team ? transport_flux_team_size : 1;}

    template<class PairBody>
    KOKKOS_INLINE_FUNCTION
    void accumulate(int64_t begin, int64_t end, const PairBody &pair_body, TransportPairFlux &sum) const
    {
        if(!team) {
            for(int64_t idx = begin; idx < end; idx++) {pair_body(idx, sum.flux, sum.wakeup);}
            return;
        }

        /* Evaluate a tile of pairs in parallel, then fold in CSR order to
         * preserve the serial FP64 summation order, including cancellations. */
        const int rank = lane();
        TransportPairFlux &row_sum = scratch[transport_flux_team_size];
        if(rank == 0) {row_sum = {};}
        for(int64_t base = begin; base < end;) {
            const int tile = (end - base < transport_flux_team_size)
                ? (int)(end - base) : transport_flux_team_size;
            if(rank < tile) {
                TransportPairFlux pair = {};
                pair_body(base + rank, pair.flux, pair.wakeup);
                scratch[rank] = pair;
            }
            team->team_barrier();
            if(rank == 0) {
                for(int p = 0; p < tile; p++) {
                    const transport_substep_out &flux = scratch[p].flux;
#ifdef RT_EVOLVE_ENERGY
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {row_sum.flux.Dt_Rad_E_gamma[k] += flux.Dt_Rad_E_gamma[k];}
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {row_sum.flux.Dt_Rad_Flux[k] += flux.Dt_Rad_Flux[k];}
#endif
#ifdef RT_INFRARED
                    row_sum.flux.Dt_Rad_E_gamma_T_weighted_IR += flux.Dt_Rad_E_gamma_T_weighted_IR;
#endif
                    row_sum.wakeup |= scratch[p].wakeup;
                }
            }
            team->team_barrier();
            base += tile;
        }
        if(rank == 0) {sum = row_sum;}
    }
};

template<class RowBody>
static void hydro_substep_launch_flux_rows(const TransportFluxExec &exec, const std::string &label,
                                         int count, const int *row_map, const int64_t *offsets,
                                         const std::string &long_label, TransportLongRowSlice long_rows,
                                         const RowBody &row_body)
{
    if(count <= 0) {return;}
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    constexpr bool split_rows = true;
#else
    constexpr bool split_rows = false;
#endif
#ifdef __HIPCC__
    Kokkos::RangePolicy<TransportFluxExec, Kokkos::LaunchBounds<256, 2>> policy(exec, 0, count);
#else
    Kokkos::RangePolicy<TransportFluxExec> policy(exec, 0, count);
#endif
    if(!split_rows || long_rows.host_count == 0) {
        Kokkos::parallel_for(label, policy, KOKKOS_LAMBDA(int q) {
            row_body(row_map ? row_map[q] : q, TransportFluxRow{nullptr, nullptr});
        });
        return;
    }
    if constexpr(split_rows) {
        Kokkos::parallel_for(label, policy, KOKKOS_LAMBDA(int q) {
            const int aa = row_map ? row_map[q] : q;
            if(offsets[aa + 1] - offsets[aa] <= transport_flux_serial_degree) {
                row_body(aa, TransportFluxRow{nullptr, nullptr});
            }
        });
        if(long_rows.host_count > 0) {
            TransportFluxTeamPolicy team_policy(exec, long_rows.host_count, transport_flux_team_size);
            team_policy.set_scratch_size(0, Kokkos::PerTeam(transport_flux_scratch_bytes));
            const int *device_long_ids = long_rows.device_ids;
            Kokkos::parallel_for(long_label, team_policy, KOKKOS_LAMBDA(const TransportFluxTeam &team) {
                auto *scratch = static_cast<TransportPairFlux *>(
                    team.team_scratch(0).get_shmem((transport_flux_team_size + 1) * sizeof(TransportPairFlux)));
                row_body(device_long_ids[team.league_rank()], TransportFluxRow{&team, scratch});
            });
            return;
        }
        /* Each team finds the long rows in an 8-row tile of the slice so
         * Peano-clustered high-degree zoom rows run across independent teams
         * with no global list, allocation, or host readback. */
        constexpr int rows_per_team = 8;
        const int tiles = (count - 1) / rows_per_team + 1;
        TransportFluxTeamPolicy team_policy(exec, tiles, transport_flux_team_size);
        team_policy.set_scratch_size(0, Kokkos::PerTeam(transport_flux_scratch_bytes));
        Kokkos::parallel_for(long_label, team_policy, KOKKOS_LAMBDA(const TransportFluxTeam &team) {
            const int base = team.league_rank() * rows_per_team;
            unsigned int mask = 0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, rows_per_team),
                [&](int slot, unsigned int &bits) {
                    if(slot >= count - base) {return;}
                    const int q = base + slot;
                    const int aa = row_map ? row_map[q] : q;
                    if(offsets[aa + 1] - offsets[aa] > transport_flux_serial_degree) {bits |= 1u << slot;}
                }, Kokkos::BOr<unsigned int>(mask));
            if(!mask) {return;}
            auto *scratch = static_cast<TransportPairFlux *>(
                team.team_scratch(0).get_shmem((transport_flux_team_size + 1) * sizeof(TransportPairFlux)));
            for(int slot = 0; mask; slot++, mask >>= 1) {
                if(mask & 1u) {
                    const int q = base + slot;
                    row_body(row_map ? row_map[q] : q, TransportFluxRow{&team, scratch});
                }
            }
        });
    }
}

struct TransportCachedCenter {
    transport_substep_local local;
    double V_i, V_i_phys, inv_V_i_phys, size;
    bool valid;
};

KOKKOS_INLINE_FUNCTION
static void hydro_substep_load_center(TransportCachedCenter &center,
                                      const transport_substep_cell_compact &ci,
                                      int span, double k_inv_a3inv)
{
    auto &local = center.local;
    local.Mass = ci.Mass;
    center.valid = (local.Mass > 0 && ci.Density > 0);
    center.V_i = center.valid ? ((double)local.Mass / (double)ci.Density) : 0.0;
    center.V_i_phys = center.V_i * k_inv_a3inv;
    center.inv_V_i_phys = center.valid ? (All.cf_a3inv * (double)ci.Density / (double)local.Mass) : 0.0;
    local.dt_hydrostep_i = ci.dt_phys * (double)span;
#ifdef SHEARING_BOX
    local.Pos = ci.Pos;
#endif
    local.Vel = ci.VelPred;
#ifdef SINK_WIND_SPAWN
    local.ConditionNumber = ci.ConditionNumber;
#endif
    const double rho_i_phys = (double)ci.Density * All.cf_a3inv;
    for(int k = 0; k < N_RT_FREQ_BINS; k++) {
        local.Rad_E_gamma[k] = ci.Rad_E_gamma_Pred[k];
        local.RT_DiffusionCoeff[k] = ci.flux_limiter(k) * C_LIGHT_CODE_REDUCED
            / (1.e-45 + ci.Rad_Kappa[k] * rho_i_phys);
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        local.ET[k] = ci.ET[k];
#endif
        local.Rad_Flux[k] = ci.Rad_Flux_Pred[k];
    }
#ifdef RT_INFRARED
    local.Radiation_Temperature = ci.Radiation_Temperature;
#endif
    if(center.valid) {
#if (NUMDIMS == 3)
        center.size = cbrt(center.V_i) * All.cf_atime;
#elif (NUMDIMS == 2)
        center.size = sqrt(center.V_i) * All.cf_atime;
#else
        center.size = center.V_i * All.cf_atime;
#endif
    }
}

#ifdef TRANSPORT_SUBSTEP_TILED_FLUX
static constexpr int transport_flux_tiled_min_rows = 1;
static constexpr int transport_flux_tiled_team_size = 64;
static constexpr int transport_flux_tiled_level_boundaries()
{
    // Setup creates one class per power of two up to the subcycle cap,
    // including the sentinel class. Only classes before the last need an end.
    int n = 0;
    for(unsigned int stride = 1; stride < TRANSPORT_SUBCYCLE && n < TRANSPORT_LEVEL_MAX_CLASSES - 1;
        stride <<= 1) {++n;}
    return n;
}

#ifdef __HIPCC__
using TransportTiledFluxPolicy = Kokkos::TeamPolicy<TransportFluxExec, Kokkos::LaunchBounds<64, 3>>;
#else
using TransportTiledFluxPolicy = Kokkos::TeamPolicy<TransportFluxExec>;
#endif

KOKKOS_INLINE_FUNCTION
static void hydro_substep_fold_pair(transport_substep_out &sum, const transport_substep_out &pair)
{
    for(int k = 0; k < N_RT_FREQ_BINS; ++k) {sum.Dt_Rad_E_gamma[k] += pair.Dt_Rad_E_gamma[k];}
    sum.Dt_Rad_E_gamma_T_weighted_IR += pair.Dt_Rad_E_gamma_T_weighted_IR;
}

template<int Boundaries = transport_flux_tiled_level_boundaries()>
KOKKOS_INLINE_FUNCTION
static int transport_tiled_row_span(const transport_level_rows &levels, int aa)
{
    if(levels.n_classes <= 0) {return 1;}
    int c = 0;
    // Count sorted class ends with constant subscripts so HIP can
    // read the launch arguments without a lane-private array.
#pragma unroll
    for(int k = 0; k < Boundaries; ++k) {
        c += k < levels.n_classes - 1 && aa >= levels.row_end[k];
    }
    const int stride = 1 << c;
    return stride < levels.sub_steps_left ? stride : levels.sub_steps_left;
}


template<int Width>
struct TransportTiledFlux {
    static constexpr int rows_per_team = transport_flux_tiled_team_size / Width;
    static constexpr bool long_rows = rows_per_team == 1;
    struct Row {
        TransportCachedCenter center;
        int64_t begin, end, pair_shift;
        int aa;
        volatile int slot_idx;
    };
    struct Tile {
        Row rows[rows_per_team];
        transport_substep_out edges[transport_flux_tiled_team_size];
    };
    using Team = TransportTiledFluxPolicy::member_type;
    static constexpr size_t scratch_bytes = sizeof(Tile) + alignof(Tile);

    int count;
    const int *row_map, *long_ids;
    const int64_t *offsets, *pair_starts;
    const int *neighbors, *active;
    transport_substep_cell_compact *cells;
    transport_substep_out *out;
    transport_level_rows levels;
    const transport_substep_pair_geom *geom;
    int64_t geom_pairs;
    double inv_a3inv, inv_atime;

    KOKKOS_INLINE_FUNCTION void operator()(const Team &team) const
    {
        auto &tile = *static_cast<Tile *>(
            team.team_scratch(0).get_shmem_aligned(sizeof(Tile), alignof(Tile)));
        const int rank = team.team_rank();
        const int slot = rank / Width;
        const int lane = rank % Width;
        const int q = team.league_rank() * rows_per_team + slot;
        auto &row = tile.rows[slot];

        if(lane == 0) {
            row.aa = -1;
            row.slot_idx = slot;
            row.begin = row.end = 0;
            if(q < count) {
                const int aa = long_rows && long_ids ? long_ids[q] : (row_map ? row_map[q] : q);
                const int64_t begin = offsets[aa];
                const int64_t end = offsets[aa + 1];
                if((end - begin > transport_flux_serial_degree) == long_rows) {
                    row.aa = aa;
                    if(begin < end) {
                        const int span = transport_tiled_row_span(levels, aa);
                        hydro_substep_load_center(row.center, cells[active[aa]], span, inv_a3inv);
                        if(row.center.valid) {
                            row.begin = begin;
                            row.end = end;
                            row.pair_shift = pair_starts ? pair_starts[aa] - begin : 0;
                        }
                    }
                }
            }
        }
        team.team_barrier();

        // Accumulate each lane's strided edge subset directly into its private LDS
        // slot tile.edges[rank] — zero inner barriers, zero cross-row max_degree
        // lockstep, and 32-bit edge offset so TransportTiledFlux<16> stays <= 128 VGPRs
        // (2 waves/SIMD on gfx90a, 0 spills), then fold once per row after 1 barrier.
        tile.edges[rank] = {};
        if(row.aa >= 0) {
            const int deg = (int)(row.end - row.begin);
            for(int d = lane; d < deg; d += Width) {
                /* Keep row.center loaded from LDS rather than LICM-hoisted into VGPRs
                 * (pure portable C++, zero inline asm, zero spills, 2 waves/SIMD on gfx90a). */
                const Row &r = tile.rows[row.slot_idx];
                const int64_t edge = r.begin + (int64_t)d;
                if(edge < geom_pairs && geom[edge].Face_Area_Norm > 0.0) {
                    transport_substep_out pair = {};
                    hydro_accumulate_neighbor_substep_cached(
                        r.center.local, pair, neighbors[edge + r.pair_shift],
                        r.center.V_i, r.center.V_i_phys, r.center.inv_V_i_phys, inv_a3inv, inv_atime,
                        r.center.size, geom[edge], cells, cells);
                    hydro_substep_fold_pair(tile.edges[rank], pair);
                }
            }
        }
        team.team_barrier();
        if(lane == 0 && row.aa >= 0) {
            transport_substep_out sum = tile.edges[slot * Width];
#pragma nounroll
            for(int k = 1; k < Width; ++k) {
                hydro_substep_fold_pair(sum, tile.edges[slot * Width + k]);
            }
            out[row.aa] = sum;
        }
    }
};
#endif

void hydro_substep_cached_launch_slice(const Kokkos::DefaultExecutionSpace &exec, int count,
                                       const int *row_map, const struct transport_level_rows klevels,
                                       const struct transport_substep_pair_geom *kgeom, int64_t kgeom_pairs,
                                       TransportLongRowSlice long_rows)
{
    if(count <= 0) {return;}
    transport_substep_kick_join_to_default_exec(exec);
#ifdef TRANSPORT_SUBSTEP_KICK_COMPACT_HBM
    if(g_substep_pending_pub_count > 0) {
        hydro_substep_dev_cache_flush_pending_boundary_publish(exec);
    }
#endif
    g_substep_dev_out_inflight = 1;
    const int64_t *offsets   = transport_substep_device_offsets();
    const int64_t *pair_starts = g_substep_dev_pair_starts;
    const int     *neighbors = transport_substep_device_neighbors();
    const int     *active    = transport_substep_device_active();
    struct transport_substep_cell_compact *cells = g_substep_dev_cells;
    struct transport_substep_out *kout_c = g_substep_dev_out;
    const double k_inv_a3inv = 1.0 / All.cf_a3inv;
    const double k_inv_atime = 1.0 / All.cf_atime;
    if(!row_map) {long_rows = hydro_substep_prefix_long_rows(count);}
#ifdef TRANSPORT_SUBSTEP_TILED_FLUX
    if(count >= transport_flux_tiled_min_rows && !gizmo_gpu_default_space_is_host()
       && klevels.n_classes <= transport_flux_tiled_level_boundaries() + 1) {
        using Short = TransportTiledFlux<16>;
        using Long = TransportTiledFlux<transport_flux_tiled_team_size>;
        TransportTiledFluxPolicy short_policy(exec, (count - 1) / Short::rows_per_team + 1,
                                              transport_flux_tiled_team_size);
        short_policy.set_scratch_size(0, Kokkos::PerTeam(Short::scratch_bytes));
        Kokkos::parallel_for("hydro_substep_cached_tiled_short", short_policy, Short{
            count, row_map, nullptr, offsets, pair_starts, neighbors, active, cells,
            kout_c, klevels, kgeom, kgeom_pairs, k_inv_a3inv, k_inv_atime});
        // If optional list staging failed, inspect each slice row on device.
        const int n_long = long_rows.host_count < 0 ? count : long_rows.host_count;
        if(n_long > 0) {
            TransportTiledFluxPolicy long_policy(exec, n_long, transport_flux_tiled_team_size);
            long_policy.set_scratch_size(0, Kokkos::PerTeam(Long::scratch_bytes));
            Kokkos::parallel_for("hydro_substep_cached_tiled_long", long_policy, Long{
                n_long, row_map, long_rows.device_ids, offsets, pair_starts, neighbors, active, cells,
                kout_c, klevels, kgeom, kgeom_pairs, k_inv_a3inv, k_inv_atime});
        }
        return;
    }
#endif
    auto cached_body = KOKKOS_LAMBDA(int aa, const TransportFluxRow &row) {
        TransportCachedCenter center;
        hydro_substep_load_center(center, cells[active[aa]],
                                  transport_level_span_of_row(klevels, aa), k_inv_a3inv);
        TransportPairFlux sum = {};
        if(center.valid) {
            const int64_t begin = offsets[aa];
            const int64_t pair_shift = pair_starts ? pair_starts[aa] - begin : 0;
            row.accumulate(begin, offsets[aa + 1], [&](int64_t idx, transport_substep_out &tout, int &) {
                if(idx >= kgeom_pairs) {return;}
                const struct transport_substep_pair_geom &g = kgeom[idx];
                if(!(g.Face_Area_Norm > 0.0)) {return;}
                hydro_accumulate_neighbor_substep_cached(
                    center.local, tout, neighbors[idx + pair_shift],
                    center.V_i, center.V_i_phys, center.inv_V_i_phys,
                    k_inv_a3inv, k_inv_atime, center.size, g, cells, cells);
            }, sum);
        }
        if(row.lane() == 0) {kout_c[aa] = sum.flux;}
    };
    hydro_substep_launch_flux_rows(exec, g_substep_cached_kernel_lbl, count, row_map, offsets,
                                   g_substep_cached_long_lbl, long_rows, cached_body);
}
#endif

#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
struct TransportFirstDiffusion {
    const transport_substep_cell_compact &cell;
    double rho_phys;

    KOKKOS_INLINE_FUNCTION MyDouble operator[](int k) const
    {
        return cell.flux_limiter(k) * C_LIGHT_CODE_REDUCED
            / (1.e-45 + cell.Rad_Kappa[k] * rho_phys);
    }
};

struct TransportFirstLocal {
    MyFloat Mass;
    double dt_hydrostep_i;
    Vec3<MyFloat> Vel;
#ifdef SINK_WIND_SPAWN
    MyFloat ConditionNumber;
#endif
    const MyDouble (&Rad_E_gamma)[N_RT_FREQ_BINS];
    TransportFirstDiffusion RT_DiffusionCoeff;
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    const SymmetricTensor2<MyDouble> (&ET)[N_RT_FREQ_BINS];
#endif
    const Vec3<MyDouble> (&Rad_Flux)[N_RT_FREQ_BINS];
#ifdef RT_INFRARED
    MyDouble Radiation_Temperature;
#endif
};

struct TransportFirstCenter {
    int64_t begin, end, pair_shift;
    int cell;
    bool valid;
    double V_i, V_i_phys, inv_V_i_phys, Particle_Size_i, dt_i;
    double hinv_i, hinv3_i, hinv4_i;
};

template <bool StoreGeometry, bool CheckWakeup>
struct TransportFirstFlux {
    const int64_t *offsets, *pair_starts;
    const int *neighbors, *active;
    const transport_substep_cell_compact *cells;
    const transport_substep_cell_geom *gcells;
    transport_substep_out *out;
    transport_substep_pair_geom *geom;
    int64_t kgeom_pairs;
    transport_level_rows levels;
    double k_inv_a3inv, k_inv_atime;
    uint64_t kTimeBinActiveMask;
    unsigned char *row_wakeup;
    int *any_wakeup;

    KOKKOS_INLINE_FUNCTION void load_center(int aa, int span, TransportFirstCenter &center) const
    {
        center.begin = offsets[aa];
        center.end = offsets[aa + 1];
        center.pair_shift = pair_starts ? pair_starts[aa] - center.begin : 0;
        center.cell = active[aa];
        const auto &ci = cells[center.cell];
        center.valid = ci.Mass > 0 && ci.Density > 0;
        if(!center.valid) {return;}
        center.V_i = (double)ci.Mass / (double)ci.Density;
        center.V_i_phys = center.V_i * k_inv_a3inv;
        center.inv_V_i_phys = All.cf_a3inv * (double)ci.Density / (double)ci.Mass;
        center.dt_i = ci.dt_phys * (double)span;
#if (NUMDIMS == 3)
        center.Particle_Size_i = cbrt(center.V_i) * All.cf_atime;
#elif (NUMDIMS == 2)
        center.Particle_Size_i = sqrt(center.V_i) * All.cf_atime;
#else
        center.Particle_Size_i = center.V_i * All.cf_atime;
#endif
        kernel_hinv(gcells[center.cell].KernelRadius, &center.hinv_i, &center.hinv3_i, &center.hinv4_i);
    }

    KOKKOS_INLINE_FUNCTION void pair(const TransportFirstCenter &center, int64_t idx,
                                     transport_substep_out &tout, int &row_needs_wakeup,
                                     double *raw_energy = nullptr, unsigned char *mask = nullptr,
                                     double *inv_dt = nullptr) const
    {
        const auto &ci = cells[center.cell];
        const auto &gi = gcells[center.cell];
        const double h_i = gi.KernelRadius;
        struct transport_substep_pair_geom *geom_slot =
            (StoreGeometry && idx < kgeom_pairs) ? &geom[idx] : nullptr;
        if(geom_slot) {geom_slot->Face_Area_Norm = 0.0;}
        if(!center.valid) {return;}
        const int j = neighbors[idx + center.pair_shift];
        const struct transport_substep_cell_compact &cj = cells[j];
        const struct transport_substep_cell_geom &gj = gcells[j];
#ifdef HYDRO_MULTIFLUID
        if(!same_lagrangian_fluid_id(gi.FluidType, gj.FluidType)) {return;}
#endif
        if(!(cj.Mass > 0 && cj.Density > 0)) {return;}
#ifdef GALSF_SUBGRID_WINDS
        if(gj.DelayTime > 0) {return;}
#endif
        double V_j, Particle_Size_j, half_dfvel, Face_Area_Norm = 0.0;
        Vec3<double> Face_Area_Vec = {};
        Vec3<MyDouble> VelPred_j;
        {
            struct kernel_hydra kernel;
            kernel.dp = gi.Pos - gj.Pos;
            nearest_xyz(kernel.dp);
            const double r2 = kernel.dp.norm_sq();
            const double h_j = gj.KernelRadius;
            if((r2 >= h_i * h_i) && (r2 >= h_j * h_j)) {return;}
            if(!(r2 > 0.0)) {return;}
            if(CheckWakeup) {
                if(!hydro_timebin_is_active_mask(kTimeBinActiveMask, (int)gj.TimeBin)) {row_needs_wakeup = 1;}
            }

            kernel.r = sqrt(r2);
            const double rinv = 1.0 / kernel.r;
            if(kernel.r < h_i) {
                kernel_main(kernel.r * center.hinv_i, center.hinv3_i, center.hinv4_i, &kernel.wk_i, &kernel.dwk_i, 0);
            } else {
                kernel.wk_i = kernel.dwk_i = 0.0;
            }
            double hinv_j = 0.0, hinv3_j = 0.0, hinv4_j = 0.0;
            kernel_hinv(h_j, &hinv_j, &hinv3_j, &hinv4_j);
            if(kernel.r < h_j) {
                kernel_main(kernel.r * hinv_j, hinv3_j, hinv4_j, &kernel.wk_j, &kernel.dwk_j, 0);
            } else {
                kernel.wk_j = kernel.dwk_j = 0.0;
            }

            V_j = (double)cj.Mass / (double)cj.Density;
#if (NUMDIMS == 3)
            Particle_Size_j = cbrt(V_j) * All.cf_atime;
#elif (NUMDIMS == 2)
            Particle_Size_j = sqrt(V_j) * All.cf_atime;
#else
            Particle_Size_j = V_j * All.cf_atime;
#endif

            double Vi_inv_corr = 1.0, Vj_inv_corr = 1.0;
            const double cnumcrit2 = ((double)CONDITION_NUMBER_DANGER) * ((double)CONDITION_NUMBER_DANGER)
                                   - (double)gi.ConditionNumber * (double)gi.ConditionNumber;
            compute_finitevol_faces(TransportFluxFaceLocal{gi.NV_T}, gj, kernel, rinv, r2, center.V_i, V_j,
                                    center.Particle_Size_i, Particle_Size_j, cnumcrit2,
                                    Face_Area_Vec, Face_Area_Norm, Vi_inv_corr, Vj_inv_corr);
            if(!(Face_Area_Norm > 0.0) || isnan(Face_Area_Norm)) {return;}

            VelPred_j = cj.VelPred;
#ifdef SHEARING_BOX
            NGB_SHEARBOX_BOUNDARY_VELCORR_(gi.Pos, gj.Pos, VelPred_j, -1);
#endif
            const Vec3<double> n_unit = Face_Area_Vec / Face_Area_Norm;
            const double face_vel_i = dot(ci.VelPred, n_unit) / All.cf_atime;
            const double face_vel_j = dot(VelPred_j, n_unit) / All.cf_atime;
            half_dfvel = 0.5 * fabs(face_vel_i - face_vel_j);

            if(geom_slot) {
                geom_slot->Face_Area_Vec[0] = Face_Area_Vec[0];
                geom_slot->Face_Area_Vec[1] = Face_Area_Vec[1];
                geom_slot->Face_Area_Vec[2] = Face_Area_Vec[2];
                geom_slot->half_dfvel       = half_dfvel;
#ifndef HYDRO_PAIR_SUBSTEP_GEOM_RT_ONLY
                geom_slot->vsig             = 0.0;
                geom_slot->r                = kernel.r;
#endif
                geom_slot->Particle_Size_j  = Particle_Size_j;
                geom_slot->Face_Area_Norm   = Face_Area_Norm;
            }
        }

        const TransportFirstLocal local{
            ci.Mass, center.dt_i, ci.VelPred,
#ifdef SINK_WIND_SPAWN
            (MyFloat)ci.ConditionNumber,
#endif
            ci.Rad_E_gamma_Pred, {ci, (double)ci.Density * All.cf_a3inv},
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            ci.ET,
#endif
            ci.Rad_Flux_Pred,
#ifdef RT_INFRARED
            ci.Radiation_Temperature,
#endif
        };
        const double dt_hydrostep = DMAX((double)local.dt_hydrostep_i, cj.dt_phys) * All.Transport_Subcycle_dt_fraction;
        const double inv_V_j = (double)cj.Density / (double)cj.Mass;
        const double L_min = DMIN(center.Particle_Size_i, Particle_Size_j);
        struct transport_pair_reciprocals pre;
        pre.V_i_phys     = center.V_i_phys;
        pre.V_j_phys     = V_j * k_inv_a3inv;
        pre.inv_V_i_phys = center.inv_V_i_phys;
        pre.inv_V_j_phys = All.cf_a3inv * inv_V_j;
        pre.inv_dt       = (dt_hydrostep > 0.0) ? (1.0 / dt_hydrostep) : 0.0;
        pre.L_min        = L_min;
        pre.inv_L_min    = (L_min > 0.0) ? (1.0 / L_min) : 0.0;
        pre.inv_atime    = k_inv_atime;
        if(inv_dt) {*inv_dt = pre.inv_dt;}
        rt_diffusion_explicit_compute_pair_impl(
            local, j, cells, cells, VelPred_j, Vec3<MyDouble>{},
            nullptr, 0.0, Face_Area_Vec, Face_Area_Norm,
            center.V_i, V_j, center.Particle_Size_i, Particle_Size_j,
            half_dfvel, nullptr, dt_hydrostep, tout, &pre, raw_energy, mask);
    }

    KOKKOS_INLINE_FUNCTION void publish(int aa, const TransportPairFlux &sum) const
    {
        out[aa] = sum.flux;
        if(CheckWakeup && sum.wakeup) {
            row_wakeup[aa] = 1;
            Kokkos::atomic_store(any_wakeup, 1);
        }
    }
};

#ifdef TRANSPORT_SUBSTEP_TILED_FLUX
#ifdef __HIPCC__
using TransportFirstTilePolicy = Kokkos::TeamPolicy<TransportFluxExec, Kokkos::LaunchBounds<64, 4>>;
#else
using TransportFirstTilePolicy = Kokkos::TeamPolicy<TransportFluxExec>;
#endif

template<int Width, int TileWidth, bool StoreGeometry, bool CheckWakeup>
struct TransportTiledFirstFlux {
    static constexpr int team_size = transport_flux_tiled_team_size;
    static constexpr int rows_per_team = team_size / Width;
    static constexpr bool long_rows = rows_per_team == 1;

    struct Row {
        TransportFirstCenter center;
        int aa;
    };
    struct Tile {
        Row rows[rows_per_team];
        struct Edge {
            double energy[N_RT_FREQ_BINS], inv_dt;
            MyFloat weighted_ir;
        } edges[rows_per_team * TileWidth];
        unsigned char masks[rows_per_team * TileWidth];
    };
    static constexpr size_t scratch_bytes = sizeof(Tile) + alignof(Tile);
    // Kokkos reserves team storage before user scratch on HIP and CUDA.
    static constexpr size_t team_scratch_bytes = scratch_bytes + sizeof(double) * (team_size + 2);
    TransportFirstFlux<StoreGeometry, CheckWakeup> flux;
    int count;
    const int *long_ids;

    KOKKOS_INLINE_FUNCTION void operator()(const TransportFirstTilePolicy::member_type &team) const
    {
        auto &tile = *static_cast<Tile *>(
            team.team_scratch(0).get_shmem_aligned(sizeof(Tile), alignof(Tile)));
        const int rank = team.team_rank();
        const int slot = rank / Width;
        const int lane = rank % Width;
        const int q = team.league_rank() * rows_per_team + slot;
        auto &row = tile.rows[slot];
        TransportPairFlux sum = {};
        if(lane == 0) {
            row.aa = -1;
            row.center.begin = row.center.end = 0;
            if(q < count) {
                const int aa = long_ids ? long_ids[q] : q;
                const int64_t degree = flux.offsets[aa + 1] - flux.offsets[aa];
                if((degree > transport_flux_serial_degree) == long_rows) {
                    row.aa = aa;
                    if(degree > 0) {
                        const int span = flux.levels.n_classes <= transport_flux_tiled_level_boundaries() + 1
                            ? transport_tiled_row_span(flux.levels, aa)
                            : transport_tiled_row_span<TRANSPORT_LEVEL_MAX_CLASSES - 1>(flux.levels, aa);
                        flux.load_center(aa, span, row.center);
                    }
                }
            }
        }
        team.team_barrier();
        int64_t max_degree = 0;
        for(int i = 0; i < rows_per_team; ++i) {
            const auto &c = tile.rows[i].center;
            const int64_t degree = c.end - c.begin;
            if(degree > max_degree) {max_degree = degree;}
        }
        for(int64_t base = 0; base < max_degree; base += TileWidth) {
            const int64_t idx = row.center.begin + base + lane;
            if(lane < TileWidth && idx < row.center.end) {
                TransportPairFlux pair = {};
                unsigned char mask = 0;
                typename Tile::Edge edge{};
                if constexpr(long_rows) {
                    flux.pair(row.center, idx, pair.flux, pair.wakeup);
                    for(int k = 0; k < N_RT_FREQ_BINS; ++k) {edge.energy[k] = pair.flux.Dt_Rad_E_gamma[k];}
                } else {
                    flux.pair(row.center, idx, pair.flux, pair.wakeup, edge.energy, &mask, &edge.inv_dt);
                }
                edge.weighted_ir = pair.flux.Dt_Rad_E_gamma_T_weighted_IR;
                const int p = slot * TileWidth + lane;
                tile.edges[p] = edge;
                tile.masks[p] = mask | (pair.wakeup ? 0x80 : 0);
            }
            team.team_barrier();
            if(lane == 0 && row.aa >= 0) {
                const int64_t remaining = row.center.end - row.center.begin - base;
                const int len = remaining < TileWidth ? (int)remaining : TileWidth;
                for(int k = 0; k < len; ++k) {
                    const int p = slot * TileWidth + k;
                    const auto &edge = tile.edges[p];
                    const unsigned char mask = tile.masks[p];
                    // Short rows previously accumulated directly in the RT
                    // routine. Long rows previously added rounded pair rates.
                    for(int band = 0; band < N_RT_FREQ_BINS; ++band) {
                        if constexpr(long_rows) {
                            sum.flux.Dt_Rad_E_gamma[band] += edge.energy[band];
                        } else if(mask & (1u << band)) {
                            sum.flux.Dt_Rad_E_gamma[band] = fma(edge.energy[band], edge.inv_dt,
                                                               sum.flux.Dt_Rad_E_gamma[band]);
                        }
                    }
                    sum.flux.Dt_Rad_E_gamma_T_weighted_IR += edge.weighted_ir;
                    if(CheckWakeup) {sum.wakeup |= (mask & 0x80) != 0;}
                }
            }
            team.team_barrier();
        }
        if(lane == 0 && row.aa >= 0) {flux.publish(row.aa, sum);}
    }
};
#endif

template <bool StoreGeometry, bool CheckWakeup>
static void hydro_substep_launch_first_flux(
    const TransportFluxExec &exec, const std::string &first_k_lbl,
    int num_active, transport_substep_pair_geom *substep_geom, int64_t substep_geom_pairs,
    transport_level_rows levels, uint64_t tb_active_mask)
{
    const TransportFirstFlux<StoreGeometry, CheckWakeup> flux{
        transport_substep_device_offsets(), g_substep_dev_pair_starts,
        transport_substep_device_neighbors(), transport_substep_device_active(),
        g_substep_dev_cells, g_substep_dev_geom_cells, g_substep_dev_out,
        substep_geom, substep_geom_pairs, levels, 1.0 / All.cf_a3inv, 1.0 / All.cf_atime,
        tb_active_mask, g_substep_first_row_wakeup, g_substep_first_any_wakeup};
    const auto long_rows = hydro_substep_prefix_long_rows(num_active);
#ifdef TRANSPORT_SUBSTEP_TILED_FLUX
    // Leave room for fixed shared memory (8 bytes on HIP, 16 on CUDA).
    constexpr size_t scratch_limit = 4080 - 16;
    using FullShort = TransportTiledFirstFlux<16, 16, StoreGeometry, CheckWakeup>;
    using FullLong = TransportTiledFirstFlux<64, 64, StoreGeometry, CheckWakeup>;
    using Short = std::conditional_t<FullShort::team_scratch_bytes <= scratch_limit, FullShort,
                                     TransportTiledFirstFlux<16, 12, StoreGeometry, CheckWakeup>>;
    using Long = std::conditional_t<FullLong::team_scratch_bytes <= scratch_limit, FullLong,
                                    TransportTiledFirstFlux<64, 48, StoreGeometry, CheckWakeup>>;
    if constexpr(N_RT_FREQ_BINS <= 7 && Short::team_scratch_bytes <= scratch_limit
                 && Long::team_scratch_bytes <= scratch_limit) {
        if(long_rows.host_count >= 0) {
            TransportFirstTilePolicy short_policy(exec, (num_active - 1) / Short::rows_per_team + 1, Short::team_size);
            short_policy.set_scratch_size(0, Kokkos::PerTeam(Short::scratch_bytes));
            Kokkos::parallel_for("hydro_substep_first_tiled_short", short_policy, Short{flux, num_active, nullptr});
            if(long_rows.host_count > 0) {
                TransportFirstTilePolicy long_policy(exec, long_rows.host_count, Long::team_size);
                long_policy.set_scratch_size(0, Kokkos::PerTeam(Long::scratch_bytes));
                Kokkos::parallel_for("hydro_substep_first_tiled_long", long_policy,
                                     Long{flux, long_rows.host_count, long_rows.device_ids});
            }
            return;
        }
    }
#endif
    {
        auto first_body = KOKKOS_LAMBDA(int aa, const TransportFluxRow &row) {
            TransportFirstCenter center;
            flux.load_center(aa, transport_level_span_of_row(flux.levels, aa), center);
            TransportPairFlux sum = {};
            if(center.valid) {
                row.accumulate(center.begin, center.end, [&](int64_t idx, transport_substep_out &out, int &wakeup) {
                    flux.pair(center, idx, out, wakeup);
                }, sum);
            } else if(StoreGeometry) {
                for(int64_t idx = center.begin + row.lane(); idx < center.end && idx < flux.kgeom_pairs; idx += row.width()) {
                    flux.geom[idx].Face_Area_Norm = 0.0;
                }
            }
            if(row.lane() == 0) {flux.publish(aa, sum);}
        };
        hydro_substep_launch_flux_rows(exec, first_k_lbl, num_active, nullptr, flux.offsets,
                                      g_substep_first_long_lbl, long_rows, first_body);
    }
}

#endif

#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
KOKKOS_INLINE_FUNCTION
static void eval_transport_wakeup_row(int aa, const int64_t *offsets, const int *neighbors,
                                      const int *active, const int64_t *pair_starts,
                                      particle_data *kp, gas_cell_data *kc, uint64_t kTimeBinActiveMask,
                                      int *kNeedWakeup, const WakeupDirtyDeviceView &kWakeupDirty, int span)
{
    const int ii = active[aa];
    if(!(kp[ii].Mass > 0) || !(kc[ii].Density > 0)) {return;}
    const int64_t pair_shift = pair_starts ? pair_starts[aa] - offsets[aa] : 0;
    for(int64_t idx = offsets[aa]; idx < offsets[aa + 1]; idx++) {
        const int j = neighbors[idx + pair_shift];
        if(hydro_timebin_is_active_mask(kTimeBinActiveMask, kp[j].TimeBin)) {continue;}
#ifdef HYDRO_MULTIFLUID
        if(!same_lagrangian_fluid_id(kp[ii].FluidType, kp[j].FluidType)) {continue;}
#endif
        struct hydro_data_in local{};
        local.Pos = kp[ii].Pos;
        local.Vel = kc[ii].VelPred;
        local.KernelRadius = kp[ii].KernelRadius;
        local.Mass = kp[ii].Mass;
        local.Density = kc[ii].Density;
        local.Pressure = kc[ii].Pressure;
        local.ConditionNumber = kc[ii].ConditionNumber;
#ifdef MHD_CONSTRAINED_GRADIENT
        if(kc[ii].FlagForConstrainedGradients == 0) {local.ConditionNumber *= -1;}
#endif
        local.FaceClosureError = kc[ii].FaceClosureError;
#ifdef HYDRO_EXACT_FACE_CLOSURE
        local.FaceClosurePhi[0] = kc[ii].FaceClosurePhi[0];
        local.FaceClosurePhi[1] = kc[ii].FaceClosurePhi[1];
        local.FaceClosurePhi[2] = kc[ii].FaceClosurePhi[2];
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
        for(int ka = 0; ka < 3; ka++) {
            for(int kb = 0; kb < 3; kb++) {
                local.FaceClosureG[ka][kb] = kc[ii].FaceClosureG[ka][kb];
                local.FaceClosureLambda[ka][kb] = kc[ii].FaceClosureLambda[ka][kb];
            }
        }
#endif
#endif
#ifdef HYDRO_SHIFTED_FACE_CENTROID
        {
            const double h_sc = (double)kp[ii].KernelRadius;
            double h_nd_sc = h_sc;
            for(int kd = 1; kd < NUMDIMS; kd++) h_nd_sc *= h_sc;
            const double V0_sc = VOLUME_NORM_COEFF_FOR_NDIMS * h_nd_sc / DMAX((double)kp[ii].NumNgb, 1.0);
            const double dfac_sc = (NUMDIMS > 1) ? (1.0 / (double)(NUMDIMS - 1)) : 1.0;
            local.CavityOffset[0] = V0_sc * dfac_sc * (double)kc[ii].NV_T_face_weights[0];
            local.CavityOffset[1] = V0_sc * dfac_sc * (double)kc[ii].NV_T_face_weights[1];
            local.CavityOffset[2] = V0_sc * dfac_sc * (double)kc[ii].NV_T_face_weights[2];
        }
#endif
        local.InternalEnergyPred = kc[ii].InternalEnergyPred;
        local.SoundSpeed = kc[ii].effective_soundspeed();
        local.dt_hydrostep_i = get_particle_timestep_in_physical(ii, kp)
                             * (double)span;
        local.DrkernNgbFactor = kp[ii].DrkernNgbFactor;
#ifdef EOS_ANEOS
        local.Temperature = kc[ii].Temperature;
#endif
        local.Gradients.Density = kc[ii].Gradients.Density;
        local.Gradients.Pressure = kc[ii].Gradients.Pressure;
        local.Gradients.Velocity = kc[ii].Gradients.Velocity;
        local.NV_T = kc[ii].NV_T;
        local.TimeBin = kp[ii].TimeBin;
#if HYDRO_REGULAR_GRID_CONSERVED_UPDATE
        local.GammaEos = (MyFloat)kc[ii].gamma_eos_value();
#endif
#if defined(HYDRO_EXPLICIT_SWEPT_VOLUME)
        local.Volume_Target = kc[ii].Volume_Target;
#endif
#ifdef MAGNETIC
        local.BPred = kc[ii].Bfield();
        local.Gradients.B = kc[ii].Gradients.B;
#ifdef DIVBCLEANING_DEDNER
        local.PhiPred = kc[ii].PhiPred / kp[ii].Mass;
        local.Gradients.Phi = kc[ii].Gradients.Phi;
#endif
#ifdef MHD_MODIFIED_GRADIENT
        local.MG_cgcoeff = kc[ii].MG_cgcoeff;
        local.MG_piece_token = kc[ii].MG_piece_token;
        local.MG_envelope = kc[ii].MG_envelope;
#endif
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
        local.Gradients.InternalEnergy = kc[ii].Gradients.InternalEnergy;
#endif
#ifdef DOGRAD_SOUNDSPEED
        local.Gradients.SoundSpeed = kc[ii].Gradients.SoundSpeed;
#endif
#if defined(EOS_TILLOTSON) || defined(EOS_ANEOS)
        local.CompositionType = kc[ii].CompositionType;
#endif
#ifdef GALSF_SUBGRID_WINDS
        local.DelayTime = kc[ii].DelayTime;
#endif
        struct hydro_data_out out{};
        struct kernel_hydra kernel{};
        struct Conserved_var_Riemann Fluxes;
        kernel.h_i = local.KernelRadius;
        kernel.sound_i = local.SoundSpeed;
        kernel.spec_egy_u_i = local.InternalEnergyPred;
        out.MaxSignalVel = kernel.sound_i;
#ifdef MAGNETIC
        {
            const double fac_magnetic_pressure_loc = 1.0 / All.cf_atime;
            kernel.b2_i = local.BPred.norm_sq();
            kernel.alfven2_i = kernel.b2_i * fac_magnetic_pressure_loc / local.Density;
            kernel.alfven2_i = DMIN(kernel.alfven2_i, 1000. * kernel.sound_i * kernel.sound_i);
        }
#endif
        const struct hydro_row_precomp row_precomp = hydro_row_precomp_init(local);
        hydro_accumulate_neighbor<true, true>(local, out, kernel, Fluxes, j,
                                  local.dt_hydrostep_i, kp, kc,
                                  kTimeBinActiveMask, kNeedWakeup, kWakeupDirty,
                                  HYDRO_PAIR_SUBSTEP_WAKEUP_ONLY, nullptr,
                                  row_precomp, nullptr);
    }
}

struct TransportWakeupReplay {
    const int64_t *offsets, *pair_starts;
    const int *neighbors, *active, *rows, *count;
    particle_data *particles;
    gas_cell_data *cells;
    uint64_t timebin_active_mask;
    int *need_wakeup;
    WakeupDirtyDeviceView dirty;
    transport_level_rows levels;
    int min_count;

    KOKKOS_INLINE_FUNCTION void operator()(int w) const
    {
        if(count && (*count < min_count || w >= *count)) {return;}
        const int aa = rows[w];
#ifdef TRANSPORT_SUBSTEP_TILED_FLUX
        const int span = transport_tiled_row_span<TRANSPORT_LEVEL_MAX_CLASSES - 1>(levels, aa);
#else
        const int span = transport_level_span_of_row(levels, aa);
#endif
        eval_transport_wakeup_row(aa, offsets, neighbors, active, pair_starts, particles, cells,
                                  timebin_active_mask, need_wakeup, dirty, span);
    }
};
#ifdef __HIPCC__
using TransportWakeupPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 1>>;
#else
using TransportWakeupPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>;
#endif
#endif

#if defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(TRANSPORT_SUBCYCLE) && defined(COSMIC_RAY_FLUID) \
    && !defined(RT_SOLVER_EXPLICIT) && !(defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_ENERGY)) \
    && !defined(CBE_INTEGRATOR_RADIATION) && (N_CR_PARTICLE_BINS >= 4)
#define TSUB_CR_BIN_CACHED_GPU 1
/* Flat (row, CR_bin) cached-geometry CR flux evaluator: eliminates N_CR_PARTICLE_BINS
 * register/private-memory arrays so each GPU thread holds a single bin in registers. */
struct HydroSubstepCachedCrBin {
    const int64_t *offsets;
    const int64_t *pair_starts;
    const int *neighbors;
    const int *active;
    struct particle_data *kp;
    struct gas_cell_data *kc;
    struct gas_cell_data *kc_write;
    struct hydro_data_out *kout;
    const struct transport_substep_pair_geom *kgeom;
    int64_t kgeom_pairs;
    struct transport_level_rows klevels;
    double k_inv_a3inv;
    double k_inv_atime;
    bool kdirect_out;
    const int *orig_rows;
    const unsigned char *d_has_ghost;
    unsigned char filter_mode;   /* 0=all, 1=interior (has_ghost==0), 2=boundary (has_ghost!=0) */

    KOKKOS_INLINE_FUNCTION
    void operator()(int64_t flat_idx) const
    {
        const int row_slot = (int)(flat_idx / N_CR_PARTICLE_BINS);
        const int k  = (int)(flat_idx - (int64_t)row_slot * N_CR_PARTICLE_BINS);
        const int aa = orig_rows ? orig_rows[row_slot] : row_slot;
        if(filter_mode != 0u && d_has_ghost != nullptr) {
            const bool hg = (d_has_ghost[aa] != 0u);
            if((filter_mode == 1u && hg) || (filter_mode == 2u && !hg)) {return;}
        }
        const int ii = active[aa];
        if(kdirect_out) {
            if(kp[ii].Type != 0) {return;}
            if(!(kp[ii].Mass > 0)) {
                kc_write[ii].DtCosmicRayEnergy[k] = 0;
#ifdef CRFLUID_EVOLVE_SPECTRUM
                kc_write[ii].DtCosmicRay_Number_in_Bin[k] = 0;
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                kc_write[ii].DtCosmicRayAlfvenEnergy[k][0] = 0;
                kc_write[ii].DtCosmicRayAlfvenEnergy[k][1] = 0;
#endif
                return;
            }
        }

        const double mass_i = kp[ii].Mass;
        const double dens_i = kc[ii].Density;
        const bool valid_i = (mass_i > 0 && dens_i > 0);
        struct cr_pair_bin_out bout = {};
        if(valid_i) {
            const double V_i = mass_i / dens_i;
            const double V_i_phys = V_i * k_inv_a3inv;
            const double inv_V_i_phys = All.cf_a3inv * dens_i / mass_i;
#if (NUMDIMS == 3)
            const double Particle_Size_i = cbrt(V_i) * All.cf_atime;
#elif (NUMDIMS == 2)
            const double Particle_Size_i = sqrt(V_i) * All.cf_atime;
#else
            const double Particle_Size_i = V_i * All.cf_atime;
#endif
            struct cr_pair_bin_i_state si = {};
            si.Mass = mass_i;
            si.dt_hydrostep_i = get_particle_timestep_in_physical(ii, kp)
                              * (double)transport_level_span_of_row(klevels, aa);
            si.scalar_i = Get_Gas_CosmicRayPressure(ii, k, kc) * All.cf_a3inv;
            si.kappa_i = kc[ii].CosmicRayDiffusionCoeff[k];
            si.flux_i_phys = kc[ii].CosmicRayFluxPred[k] * inv_V_i_phys;
            si.inv_gamma_cr_m1 = 1.0 / (GAMMA_COSMICRAY(k) - 1.);
#ifdef CRFLUID_EVOLVE_SPECTRUM
            si.num_to_egy_i = CR_return_flux_number_to_energy_ratio(ii, k, kc);
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
            si.alfven_i[0] = kc[ii].CosmicRayAlfvenEnergyPred[k][0];
            si.alfven_i[1] = kc[ii].CosmicRayAlfvenEnergyPred[k][1];
#endif
            const int64_t row_beg = offsets[aa], row_end = offsets[aa + 1];
            const int64_t pair_shift = pair_starts ? (pair_starts[aa] - row_beg) : 0;
            for(int64_t idx = row_beg; idx < row_end; idx++) {
                if(idx >= kgeom_pairs) {continue;}
                const struct transport_substep_pair_geom &g = kgeom[idx];
                if(!(g.Face_Area_Norm > 0.0)) {continue;}
                cosmic_ray_diffusion_compute_pair_cached_bin(
                    k, si, neighbors[idx + pair_shift],
                    V_i_phys, inv_V_i_phys, k_inv_a3inv, k_inv_atime, Particle_Size_i,
                    g, kp, kc, bout);
            }
        }

        if(kdirect_out) {
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_EVOLVE_SPECTRUM)
            kc_write[ii].DtCosmicRayEnergy[k] = bout.dt_egy + kc[ii].DtCosmicRayEnergy_StreamingLoss[k];
#else
            kc_write[ii].DtCosmicRayEnergy[k] = bout.dt_egy;
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
            kc_write[ii].DtCosmicRay_Number_in_Bin[k] = bout.dt_num;
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
            kc_write[ii].DtCosmicRayAlfvenEnergy[k][0] = bout.dt_wave[0];
            kc_write[ii].DtCosmicRayAlfvenEnergy[k][1] = bout.dt_wave[1];
#endif
        } else {
            kout[aa].DtCosmicRayEnergy[k] = bout.dt_egy;
#ifdef CRFLUID_EVOLVE_SPECTRUM
            kout[aa].DtCosmicRay_Number_in_Bin[k] = bout.dt_num;
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
            kout[aa].DtCosmicRayAlfvenEnergy[k][0] = bout.dt_wave[0];
            kout[aa].DtCosmicRayAlfvenEnergy[k][1] = bout.dt_wave[1];
#endif
        }
    }
};

/* Shared neighbor-parallel TeamPolicy configuration for CR flux & gradient kernels.
 * Keeps league sizes safely below Kokkos HIP gridDim.x / signed-int wrap limits. */
#if defined(KOKKOS_ENABLE_HIP)
static constexpr int TSUB_CR_TEAM_SIZE = 64;
using TsubCrBinTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 2>>;
using TsubCrGeomTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 1>>;
#elif defined(KOKKOS_ENABLE_CUDA)
static constexpr int TSUB_CR_TEAM_SIZE = 32;
using TsubCrBinTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
using TsubCrGeomTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
#else
static constexpr int TSUB_CR_TEAM_SIZE = 1;
using TsubCrBinTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
using TsubCrGeomTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
#endif
static constexpr int64_t TSUB_CR_TEAM_MAX_LEAGUE = 16777216LL;
static_assert(TSUB_CR_TEAM_SIZE >= 1 && (TSUB_CR_TEAM_SIZE & (TSUB_CR_TEAM_SIZE - 1)) == 0,
              "TSUB_CR_TEAM_SIZE must be a power of two");

struct HydroSubstepCachedCrBinTeam {
    const int64_t *offsets;
    const int64_t *pair_starts;
    const int *neighbors;
    const int *active;
    struct particle_data *kp;
    struct gas_cell_data *kc;
    struct gas_cell_data *kc_write;
    struct hydro_data_out *kout;
    const struct transport_substep_pair_geom *kgeom;
    int64_t kgeom_pairs;
    struct transport_level_rows klevels;
    double k_inv_a3inv;
    double k_inv_atime;
    bool kdirect_out;
    const int *orig_rows;
    const unsigned char *d_has_ghost;
    unsigned char filter_mode;   /* 0=all, 1=interior (has_ghost==0), 2=boundary (has_ghost!=0) */

    struct Shared {
        struct cr_pair_bin_i_state si;
        double V_i_phys, inv_V_i_phys, Particle_Size_i;
        int64_t row_beg, row_end, pair_shift;
        int aa, k, ii, valid;
        double red_egy[TSUB_CR_TEAM_SIZE];
#ifdef CRFLUID_EVOLVE_SPECTRUM
        double red_num[TSUB_CR_TEAM_SIZE];
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
        double red_w0[TSUB_CR_TEAM_SIZE];
        double red_w1[TSUB_CR_TEAM_SIZE];
#endif
    };

    static size_t shmem_bytes() { return sizeof(Shared) + alignof(Shared); }

    KOKKOS_INLINE_FUNCTION
    void operator()(const TsubCrBinTeamPolicy::member_type &team) const
    {
        const int64_t flat_idx = (int64_t)team.league_rank();
        const int row_slot = (int)(flat_idx / N_CR_PARTICLE_BINS);
        const int aa = orig_rows ? orig_rows[row_slot] : row_slot;
        /* Team-uniform early return BEFORE any team_barrier (also gates non-gas zeroing). */
        if(filter_mode != 0u && d_has_ghost != nullptr) {
            const bool hg = (d_has_ghost[aa] != 0u);
            if((filter_mode == 1u && hg) || (filter_mode == 2u && !hg)) {return;}
        }
        auto &sh = *static_cast<Shared *>(
            team.team_scratch(0).get_shmem_aligned(sizeof(Shared), alignof(Shared)));
        const int lane = team.team_rank();
        const int tsz  = team.team_size();
        if(lane == 0) {
            const int k  = (int)(flat_idx - (int64_t)row_slot * N_CR_PARTICLE_BINS);
            const int ii = active[aa];
            sh.aa = aa; sh.k = k; sh.ii = ii; sh.valid = 0;
            if(kdirect_out && (kp[ii].Type != 0 || !(kp[ii].Mass > 0))) {
                if(kp[ii].Type == 0) {
                    kc_write[ii].DtCosmicRayEnergy[k] = 0;
#ifdef CRFLUID_EVOLVE_SPECTRUM
                    kc_write[ii].DtCosmicRay_Number_in_Bin[k] = 0;
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                    kc_write[ii].DtCosmicRayAlfvenEnergy[k][0] = 0;
                    kc_write[ii].DtCosmicRayAlfvenEnergy[k][1] = 0;
#endif
                }
            } else {
                const double mass_i = kp[ii].Mass;
                const double dens_i = kc[ii].Density;
                if(mass_i > 0 && dens_i > 0) {
                    const double V_i = mass_i / dens_i;
                    sh.V_i_phys = V_i * k_inv_a3inv;
                    sh.inv_V_i_phys = All.cf_a3inv * dens_i / mass_i;
#if (NUMDIMS == 3)
                    sh.Particle_Size_i = cbrt(V_i) * All.cf_atime;
#elif (NUMDIMS == 2)
                    sh.Particle_Size_i = sqrt(V_i) * All.cf_atime;
#else
                    sh.Particle_Size_i = V_i * All.cf_atime;
#endif
                    sh.si = {};
                    sh.si.Mass = mass_i;
                    sh.si.dt_hydrostep_i = get_particle_timestep_in_physical(ii, kp)
                                         * (double)transport_level_span_of_row(klevels, aa);
                    sh.si.scalar_i = Get_Gas_CosmicRayPressure(ii, k, kc) * All.cf_a3inv;
                    sh.si.kappa_i = kc[ii].CosmicRayDiffusionCoeff[k];
                    sh.si.flux_i_phys = kc[ii].CosmicRayFluxPred[k] * sh.inv_V_i_phys;
                    sh.si.inv_gamma_cr_m1 = 1.0 / (GAMMA_COSMICRAY(k) - 1.);
#ifdef CRFLUID_EVOLVE_SPECTRUM
                    sh.si.num_to_egy_i = CR_return_flux_number_to_energy_ratio(ii, k, kc);
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                    sh.si.alfven_i[0] = kc[ii].CosmicRayAlfvenEnergyPred[k][0];
                    sh.si.alfven_i[1] = kc[ii].CosmicRayAlfvenEnergyPred[k][1];
#endif
                    sh.row_beg = offsets[aa];
                    sh.row_end = offsets[aa + 1];
                    sh.pair_shift = pair_starts ? (pair_starts[aa] - sh.row_beg) : 0;
                    sh.valid = 1;
                } else {
                    sh.valid = 2; /* write zeros at lane 0 */
                }
            }
        }
        team.team_barrier();
        if(sh.valid == 0) {return;}

        struct cr_pair_bin_out bout = {};
        if(sh.valid == 1) {
            const int k = sh.k;
            const int64_t end_lim = (sh.row_end < kgeom_pairs) ? sh.row_end : kgeom_pairs;
            for(int64_t idx = sh.row_beg + lane; idx < end_lim; idx += tsz) {
                const struct transport_substep_pair_geom &g = kgeom[idx];
                if(!(g.Face_Area_Norm > 0.0)) {continue;}
                cosmic_ray_diffusion_compute_pair_cached_bin(
                    k, sh.si, neighbors[idx + sh.pair_shift],
                    sh.V_i_phys, sh.inv_V_i_phys, k_inv_a3inv, k_inv_atime, sh.Particle_Size_i,
                    g, kp, kc, bout);
            }
        }
        sh.red_egy[lane] = bout.dt_egy;
#ifdef CRFLUID_EVOLVE_SPECTRUM
        sh.red_num[lane] = bout.dt_num;
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
        sh.red_w0[lane] = bout.dt_wave[0];
        sh.red_w1[lane] = bout.dt_wave[1];
#endif
        team.team_barrier();
        for(int s = TSUB_CR_TEAM_SIZE >> 1; s > 0; s >>= 1) {
            if(lane < s && lane + s < tsz) {
                sh.red_egy[lane] += sh.red_egy[lane + s];
#ifdef CRFLUID_EVOLVE_SPECTRUM
                sh.red_num[lane] += sh.red_num[lane + s];
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                sh.red_w0[lane] += sh.red_w0[lane + s];
                sh.red_w1[lane] += sh.red_w1[lane + s];
#endif
            }
            team.team_barrier();
        }
        if(lane == 0) {
            const int ii = sh.ii;
            const int aa = sh.aa;
            const int k  = sh.k;
            if(kdirect_out) {
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_EVOLVE_SPECTRUM)
                kc_write[ii].DtCosmicRayEnergy[k] = sh.red_egy[0] + kc[ii].DtCosmicRayEnergy_StreamingLoss[k];
#else
                kc_write[ii].DtCosmicRayEnergy[k] = sh.red_egy[0];
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
                kc_write[ii].DtCosmicRay_Number_in_Bin[k] = sh.red_num[0];
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                kc_write[ii].DtCosmicRayAlfvenEnergy[k][0] = sh.red_w0[0];
                kc_write[ii].DtCosmicRayAlfvenEnergy[k][1] = sh.red_w1[0];
#endif
            } else {
                kout[aa].DtCosmicRayEnergy[k] = sh.red_egy[0];
#ifdef CRFLUID_EVOLVE_SPECTRUM
                kout[aa].DtCosmicRay_Number_in_Bin[k] = sh.red_num[0];
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                kout[aa].DtCosmicRayAlfvenEnergy[k][0] = sh.red_w0[0];
                kout[aa].DtCosmicRayAlfvenEnergy[k][1] = sh.red_w1[0];
#endif
            }
        }
    }
};

/* Neighbor-parallel TeamPolicy sub-step-0 geometry + Riemann + wakeup pass for
 * TSUB_CR_BIN_CACHED_GPU when kdirect_out == true. Loads the ~496 B compact
 * hydro_substep_geom_in + 40 B hydro_row_precomp_geom ONCE per row into LDS and
 * distributes all CSR neighbors across the wavefront/warp with zero reduction. */
struct HydroPairRowsGeomTeam {
    const int64_t *offsets;
    const int64_t *pair_starts;
    const int *neighbors;
    const int *active;
    struct particle_data *kp;
    struct gas_cell_data *kc;
    struct particle_data *kp_write;
    uint64_t kTimeBinActiveMask;
    int *kNeedWakeup;
    WakeupDirtyDeviceView kWakeupDirty;
    int kmode;
    double *kvsig;
    struct transport_substep_pair_geom *kgeom;
    int64_t kgeom_pairs;
    struct transport_level_rows klevels;

    struct Shared {
        struct hydro_substep_geom_in local;
        struct hydro_row_precomp_geom row_precomp;
        double b2_i, alfven2_i;
        int64_t row_beg, row_end, pair_shift;
        int ii, valid;
    };

    static size_t shmem_bytes() { return sizeof(Shared) + alignof(Shared); }

    KOKKOS_INLINE_FUNCTION
    void operator()(const TsubCrGeomTeamPolicy::member_type &team) const
    {
        auto &sh = *static_cast<Shared *>(
            team.team_scratch(0).get_shmem_aligned(sizeof(Shared), alignof(Shared)));
        const int lane = team.team_rank();
        const int tsz  = team.team_size();
        const int aa   = team.league_rank();
        if(lane == 0) {
            const int ii = active[aa];
            sh.ii = ii;
            sh.row_beg = offsets[aa];
            sh.row_end = offsets[aa + 1];
            sh.pair_shift = pair_starts ? (pair_starts[aa] - sh.row_beg) : 0;
            sh.valid = 0;
            if(kp[ii].Type == 0 && kp[ii].Mass > 0 && kc[ii].Density > 0) {
                memset(&sh.local, 0, sizeof(sh.local));
                sh.local.Pos = kp[ii].Pos;
                sh.local.Vel = kc[ii].VelPred;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                sh.local.ParticleVel = kc[ii].ParticleVel;
#endif
                sh.local.KernelRadius = kp[ii].KernelRadius;
                sh.local.Mass = kp[ii].Mass;
                sh.local.Density = kc[ii].Density;
                sh.local.Pressure = kc[ii].Pressure;
                sh.local.ConditionNumber = kc[ii].ConditionNumber;
#ifdef MHD_CONSTRAINED_GRADIENT
                if(kc[ii].FlagForConstrainedGradients == 0) {sh.local.ConditionNumber *= -1;}
#endif
                sh.local.FaceClosureError = kc[ii].FaceClosureError;
                sh.local.InternalEnergyPred = kc[ii].InternalEnergyPred;
                sh.local.SoundSpeed = kc[ii].effective_soundspeed();
                sh.local.dt_hydrostep_i = get_particle_timestep_in_physical(ii, kp)
                                        * (double)transport_level_span_of_row(klevels, aa);
                sh.local.DrkernNgbFactor = kp[ii].DrkernNgbFactor;
#ifdef EOS_ANEOS
                sh.local.Temperature = kc[ii].Temperature;
#endif
                sh.local.Gradients.Density = kc[ii].Gradients.Density;
                sh.local.Gradients.Pressure = kc[ii].Gradients.Pressure;
                sh.local.Gradients.Velocity = kc[ii].Gradients.Velocity;
                sh.local.NV_T = kc[ii].NV_T;
                sh.local.TimeBin = kp[ii].TimeBin;
#ifdef MAGNETIC
                sh.local.BPred = kc[ii].Bfield();
                sh.local.Gradients.B = kc[ii].Gradients.B;
#ifdef DIVBCLEANING_DEDNER
                sh.local.PhiPred = kc[ii].PhiPred / kp[ii].Mass;
                sh.local.Gradients.Phi = kc[ii].Gradients.Phi;
#endif
#ifdef MHD_MODIFIED_GRADIENT
                sh.local.MG_cgcoeff = kc[ii].MG_cgcoeff;
                sh.local.MG_piece_token = kc[ii].MG_piece_token;
                sh.local.MG_envelope = kc[ii].MG_envelope;
#endif
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
                sh.local.Gradients.InternalEnergy = kc[ii].Gradients.InternalEnergy;
#endif
#ifdef DOGRAD_SOUNDSPEED
                sh.local.Gradients.SoundSpeed = kc[ii].Gradients.SoundSpeed;
#endif
#if defined(KERNEL_CRK_FACES)
                for(int k = 0; k < 16; k++) {sh.local.Tensor_CRK_Face_Corrections[k] = kc[ii].Tensor_CRK_Face_Corrections[k];}
#endif
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)
                sh.local.CompositionType = kc[ii].CompositionType;
#endif
#ifdef EOS_ELASTIC
                sh.local.RecentYieldMemory = kc[ii].RecentYieldMemory;
#endif
                sh.row_precomp = hydro_row_precomp_init<true>(sh.local);
                sh.b2_i = 0.0;
                sh.alfven2_i = 0.0;
#ifdef MAGNETIC
                {
                    const double fac_mag = 1.0 / All.cf_atime;
                    sh.b2_i = sh.local.BPred.norm_sq();
                    double a2 = sh.b2_i * fac_mag / sh.local.Density;
                    sh.alfven2_i = DMIN(a2, 1000. * sh.local.SoundSpeed * sh.local.SoundSpeed);
                }
#endif
                sh.valid = 1;
            }
        }
        team.team_barrier();
        if(!sh.valid) {
            if(kmode == HYDRO_PAIR_SUBSTEP_FIRST && kgeom != nullptr) {
                const int64_t end_lim = (sh.row_end < kgeom_pairs) ? sh.row_end : kgeom_pairs;
                for(int64_t idx = sh.row_beg + lane; idx < end_lim; idx += tsz) {
                    kgeom[idx].Face_Area_Norm = 0.0f;
                }
            }
            return;
        }

        const int ii = sh.ii;
        struct hydro_substep_geom_out out = {};
        out.MaxSignalVel = sh.local.SoundSpeed;
        struct kernel_hydra kernel = {};
        kernel.h_i = sh.local.KernelRadius;
        kernel.sound_i = sh.local.SoundSpeed;
        kernel.spec_egy_u_i = sh.local.InternalEnergyPred;
#ifdef MAGNETIC
        kernel.b2_i = sh.b2_i;
        kernel.alfven2_i = sh.alfven2_i;
#endif
        struct Conserved_var_Riemann Fluxes;
        for(int64_t idx = sh.row_beg + lane; idx < sh.row_end; idx += tsz) {
            struct transport_substep_pair_geom *geom_slot =
                (kmode == HYDRO_PAIR_SUBSTEP_FIRST && kgeom != nullptr && idx < kgeom_pairs)
                ? &kgeom[idx] : nullptr;
            if(geom_slot) {geom_slot->Face_Area_Norm = 0.0;}
            const int j = neighbors[idx + sh.pair_shift];
#ifdef HYDRO_MULTIFLUID
            if(!same_lagrangian_fluid_id(kp[ii].FluidType, kp[j].FluidType)) {continue;}
#endif
            hydro_accumulate_neighbor<true, false, true>(sh.local, out, kernel, Fluxes, j,
                                      sh.local.dt_hydrostep_i, kp, kc,
                                      kTimeBinActiveMask, kNeedWakeup, kWakeupDirty,
                                      kmode, kvsig ? &kvsig[idx] : nullptr,
                                      sh.row_precomp, geom_slot, kp_write);
        }
    }
};
#endif
#if defined(TSUB_CR_GPU_PIPELINE_ELIGIBLE) && !defined(TSUB_CR_BIN_CACHED_GPU)
static_assert(false, "TSUB_CR_GPU_PIPELINE_ELIGIBLE requires TSUB_CR_BIN_CACHED_GPU");
#endif

/* The same row evaluator serves the full-hydro and transport-only launches. */
template <bool IsSubstep, bool SkipCrFlux = false>
struct HydroPairRows {
    const int64_t *offsets;
    const int64_t *pair_starts;
    const int *neighbors;
    const int *active;
    struct particle_data *kp;
    struct gas_cell_data *kc;
    struct particle_data *kp_write;
    struct gas_cell_data *kc_write;
    struct hydro_data_out *kout;
    uint64_t kTimeBinActiveMask;
    int *kNeedWakeup;
    WakeupDirtyDeviceView kWakeupDirty;
    int kmode;
    double *kvsig;
    struct transport_substep_pair_geom *kgeom;
    int64_t kgeom_pairs;
    struct transport_level_rows klevels;
    bool kdirect_out;
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    const double *ismdc;
    int ismdc_n;
#endif

    KOKKOS_INLINE_FUNCTION
    void operator()(int aa) const
    {
        const int pair_mode = IsSubstep ? kmode : HYDRO_PAIR_HYDRO_PASS;
        int ii = active[aa];
        if(kdirect_out) {
            if(kp[ii].Type != 0) {
                if constexpr (IsSubstep && SkipCrFlux) {
                    if(pair_mode == HYDRO_PAIR_SUBSTEP_FIRST && kgeom != nullptr) {
                        const int64_t end_lim = (offsets[aa + 1] < kgeom_pairs) ? offsets[aa + 1] : kgeom_pairs;
                        for(int64_t idx = offsets[aa]; idx < end_lim; idx++) {kgeom[idx].Face_Area_Norm = 0.0f;}
                    }
                }
                return;
            } /* non-gas slots have no CellP entry */
            if(kp[ii].Mass <= 0 || (IsSubstep && SkipCrFlux && !(kc[ii].Density > 0))) {
                if constexpr (IsSubstep && SkipCrFlux) {
                    if(pair_mode == HYDRO_PAIR_SUBSTEP_FIRST && kgeom != nullptr) {
                        const int64_t end_lim = (offsets[aa + 1] < kgeom_pairs) ? offsets[aa + 1] : kgeom_pairs;
                        for(int64_t idx = offsets[aa]; idx < end_lim; idx++) {kgeom[idx].Face_Area_Norm = 0.0f;}
                    }
                }
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_ENERGY)
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {kc_write[ii].Dt_Rad_E_gamma[kf] = 0;}
#elif defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_ENERGY)
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {kc_write[ii].Dt_Rad_E_gamma[kf] = 0;}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {kc_write[ii].Dt_Rad_Flux[kf] = {};}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
                kc_write[ii].Dt_Rad_E_gamma_T_weighted_IR = 0;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_INTENSITIES)
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {for(int k_dir = 0; k_dir < N_RT_INTENSITY_BINS; k_dir++) {kc_write[ii].Dt_Rad_Intensity[kf][k_dir] = 0;}}
#endif
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) for(int km = 0; km < 9; km++) {kc_write[ii].CBE_Rad_moments_dt[kf][kb][km] = 0;}
#ifdef RT_INFRARED
                for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {kc_write[ii].CBE_Rad_IR_S_dt[kb] = 0;}
#endif
#endif
#ifdef COSMIC_RAY_FLUID
                if constexpr (!SkipCrFlux) {
                    for(int kb = 0; kb < N_CR_PARTICLE_BINS; kb++) {
                        kc_write[ii].DtCosmicRayEnergy[kb] = 0;
#if defined(CRFLUID_EVOLVE_SPECTRUM)
                        kc_write[ii].DtCosmicRay_Number_in_Bin[kb] = 0;
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                        for(int kAlf = 0; kAlf < 2; kAlf++) {kc_write[ii].DtCosmicRayAlfvenEnergy[kb][kAlf] = 0;}
#endif
                    }
                }
#endif
                return;
            }
        }

        /* particle2in equivalent: load searching particle data.
         * When IsSubstep && SkipCrFlux, use the compact scalar geometry structs so
         * the GPU kernel never stack-allocates unused CR/Metallicity/output arrays. */
        constexpr bool UseCompactGeom = (IsSubstep && SkipCrFlux);
        using LocalIn = std::conditional_t<UseCompactGeom, struct hydro_substep_geom_in, struct hydro_data_in>;
        using LocalOut = std::conditional_t<UseCompactGeom, struct hydro_substep_geom_out, struct hydro_data_out>;
        LocalIn local;
        memset(&local, 0, sizeof(local));
        local.Pos = kp[ii].Pos;
        local.Vel = kc[ii].VelPred;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        local.ParticleVel = kc[ii].ParticleVel; /* the faces move with the mesh-generating points, not with the fluid */
#endif
        local.KernelRadius = kp[ii].KernelRadius;
        local.Mass = kp[ii].Mass;
        local.Density = kc[ii].Density;
        local.Pressure = kc[ii].Pressure;
        local.ConditionNumber = kc[ii].ConditionNumber;
#ifdef MHD_CONSTRAINED_GRADIENT
        if(kc[ii].FlagForConstrainedGradients == 0) {local.ConditionNumber *= -1;} /* sign encodes gradient flag status, matching particle2in_hydra */
#endif
        local.FaceClosureError = kc[ii].FaceClosureError;
        if constexpr (!UseCompactGeom) {
#ifdef HYDRO_EXACT_FACE_CLOSURE
            local.FaceClosurePhi[0] = kc[ii].FaceClosurePhi[0];
            local.FaceClosurePhi[1] = kc[ii].FaceClosurePhi[1];
            local.FaceClosurePhi[2] = kc[ii].FaceClosurePhi[2];
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
            for(int ka = 0; ka < 3; ka++) {
                for(int kb = 0; kb < 3; kb++) {
                    local.FaceClosureG[ka][kb] = kc[ii].FaceClosureG[ka][kb];
                    local.FaceClosureLambda[ka][kb] = kc[ii].FaceClosureLambda[ka][kb];
                }
            }
#endif
#endif
#ifdef HYDRO_SHIFTED_FACE_CENTROID
            {
                const double h_sc = (double)kp[ii].KernelRadius;
                double h_nd_sc = h_sc;
                for(int kd = 1; kd < NUMDIMS; kd++) h_nd_sc *= h_sc;
                const double V0_sc = VOLUME_NORM_COEFF_FOR_NDIMS * h_nd_sc / DMAX((double)kp[ii].NumNgb, 1.0);
                const double dfac_sc = (NUMDIMS > 1) ? (1.0 / (double)(NUMDIMS - 1)) : 1.0;
                local.CavityOffset[0] = V0_sc * dfac_sc * (double)kc[ii].NV_T_face_weights[0];
                local.CavityOffset[1] = V0_sc * dfac_sc * (double)kc[ii].NV_T_face_weights[1];
                local.CavityOffset[2] = V0_sc * dfac_sc * (double)kc[ii].NV_T_face_weights[2];
            }
#endif
        }
        local.InternalEnergyPred = kc[ii].InternalEnergyPred;
        local.SoundSpeed = kc[ii].effective_soundspeed();
        local.dt_hydrostep_i = get_particle_timestep_in_physical(ii, kp);
        local.dt_hydrostep_i *= (double)transport_level_span_of_row(klevels, aa);   /* the face limiters act over the sub-steps this row's update covers */
        local.DrkernNgbFactor = kp[ii].DrkernNgbFactor;
#ifdef EOS_ANEOS
        local.Temperature = kc[ii].Temperature;
#endif
        local.Gradients.Density = kc[ii].Gradients.Density;
        local.Gradients.Pressure = kc[ii].Gradients.Pressure;
        local.Gradients.Velocity = kc[ii].Gradients.Velocity;
        local.NV_T = kc[ii].NV_T;
        local.TimeBin = kp[ii].TimeBin;
        if constexpr (!UseCompactGeom) {
#if HYDRO_REGULAR_GRID_CONSERVED_UPDATE
            local.GammaEos = (MyFloat)kc[ii].gamma_eos_value();
#endif
#if defined(HYDRO_EXPLICIT_SWEPT_VOLUME)
            local.Volume_Target = kc[ii].Volume_Target;
#endif
        }
        if constexpr (!UseCompactGeom) {
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
            local.CBE_Rad_dt_face=get_particle_timestep_in_physical(ii,kp);
            for(int kf=0;kf<N_RT_FREQ_BINS;kf++) {
                local.Rad_Kappa[kf]=kc[ii].Rad_Kappa[kf];
                for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) for(int km=0;km<9;km++)
                    local.CBE_Rad_moments_pred[kf][kb][km]=kc[ii].CBE_Rad_moments_pred[kf][kb][km];
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
                for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) for(int km=0;km<9;km++) for(int kd=0;kd<3;kd++)
                    local.CBE_Rad_gradients[kf][kb][km][kd]=kc[ii].CBE_Rad_gradients[kf][kb][km][kd];
#endif
            }
#ifdef RT_INFRARED
            for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) {
                local.CBE_Rad_IR_S_pred[kb]=kc[ii].CBE_Rad_IR_S_pred[kb];
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
                for(int kd=0;kd<3;kd++) local.CBE_Rad_IR_S_gradients[kb][kd]=kc[ii].CBE_Rad_IR_S_gradients[kb][kd];
#endif
            }
#endif
#endif
        }
#ifdef MAGNETIC
        local.BPred = kc[ii].Bfield(); /* Bfield() = BPred * Density/Mass: convert from mass-weighted storage to physical B */
        local.Gradients.B = kc[ii].Gradients.B;
        if constexpr (!UseCompactGeom) {
#ifdef MHD_BATTERY_MECHANISMS
#if (MHD_BATTERY_MECHANISMS & 1)
            local.Gradients.ElectronNumberDensity = kc[ii].Gradients.ElectronNumberDensity;
            local.Gradients.ElectronTemperature = kc[ii].Gradients.ElectronTemperature;
#endif
#endif
        }
#ifdef DIVBCLEANING_DEDNER
        local.PhiPred = kc[ii].PhiPred / kp[ii].Mass;
        local.Gradients.Phi = kc[ii].Gradients.Phi;
#endif
#ifdef MHD_MODIFIED_GRADIENT
        local.MG_cgcoeff = kc[ii].MG_cgcoeff;
        local.MG_piece_token = kc[ii].MG_piece_token;
        local.MG_envelope = kc[ii].MG_envelope;
#endif
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
        local.Gradients.InternalEnergy = kc[ii].Gradients.InternalEnergy;
#endif
#ifdef DOGRAD_SOUNDSPEED
        local.Gradients.SoundSpeed = kc[ii].Gradients.SoundSpeed;
#endif
        if constexpr (!UseCompactGeom) {
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
            for(int k=0;k<NUM_METAL_SPECIES;k++) {local.Metallicity[k] = kp[ii].Metallicity[k];}
#endif
#ifdef COSMIC_RAY_FLUID
            if constexpr (!SkipCrFlux) {
                for(int k=0;k<N_CR_PARTICLE_BINS;k++) {local.CosmicRayPressure[k] = Get_Gas_CosmicRayPressure(ii, k, kc);}
            }
#endif
            if constexpr (!IsSubstep) {
#ifdef CONDUCTION
                local.Kappa_Conduction = kc[ii].Kappa_Conduction;
#endif
#ifdef VISCOSITY
                local.Eta_ShearViscosity = kc[ii].Eta_ShearViscosity;
                local.Zeta_BulkViscosity = kc[ii].Zeta_BulkViscosity;
#endif
#ifdef TURB_DIFFUSION
                local.TD_DiffCoeff = kc[ii].TD_DiffCoeff;
#endif
            }
        }
#if defined(KERNEL_CRK_FACES)
        for(int k=0;k<16;k++) {local.Tensor_CRK_Face_Corrections[k] = kc[ii].Tensor_CRK_Face_Corrections[k];}
#endif
        if constexpr (!UseCompactGeom) {
#ifdef HYDRO_SPH
            local.DrkernHydroSumFactor = kc[ii].DrkernHydroSumFactor;
#if defined(SPHAV_CD10_VISCOSITY_SWITCH)
            local.alpha = kc[ii].alpha_limiter * kc[ii].alpha;
#else
            local.alpha = kc[ii].alpha_limiter;
#endif
#endif
#ifdef HYDRO_PRESSURE_SPH
            local.EgyWtRho = kc[ii].EgyWtDensity;
#endif
            if constexpr (!IsSubstep) {
#ifdef MHD_NON_IDEAL
                local.Eta_MHD_OhmicResistivity_Coeff = kc[ii].Eta_MHD_OhmicResistivity_Coeff;
                local.Eta_MHD_HallEffect_Coeff = kc[ii].Eta_MHD_HallEffect_Coeff;
                local.Eta_MHD_AmbiPolarDiffusion_Coeff = kc[ii].Eta_MHD_AmbiPolarDiffusion_Coeff;
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
                local.NonIdealMHDFlux = kc[ii].NonIdealMHDFluxPred;
#endif
#endif
            }
#if defined(SPH_TP12_ARTIFICIAL_RESISTIVITY)
            local.Balpha = kc[ii].Balpha;
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
            for(int k=0;k<NUM_METAL_SPECIES;k++) {local.Gradients.Metallicity[k] = kc[ii].Gradients.Metallicity[k];}
#endif
#if defined(GALSF_ISMDUSTCHEM_MODEL) && (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME)))
            /* local.Metallicity field gated by TURB_DIFF_METALS||(METALS&&MFV)
             * in hydro_structs.h:129 — original bare ISMDUSTCHEM gate here
             * was over-broad and never compiled for METALS+MFM+ISMDC. */
            for(int ki=0;ki<ismdc_n;ki++) {local.Metallicity[ISMDUSTCHEM_SPECIES_OFFSET_IN_METALLICITY+ki] = ismdc[aa*ismdc_n+ki];}
#endif
#ifdef CHIMES_TURB_DIFF_IONS
            for(int k=0;k<All.ChimesNumSpecies;k++) {local.ChimesNIons[k] = kc[ii].ChimesNIons[k];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
            for(int k=0;k<N_RT_FREQ_BINS;k++) {local.Gradients.Rad_E_gamma_ET[k] = kc[ii].Gradients.Rad_E_gamma_ET[k];}
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
            for(int k=0;k<N_RT_FREQ_BINS;k++) {
                for(int k2=0;k2<3;k2++) {local.Gradients.Rad_E_gamma_Grad[k][k2] = kc[ii].Gradients.Rad_E_gamma_Grad[k][k2];}
                for(int k2=0;k2<3;k2++) {for(int k3=0;k3<3;k3++) {local.Gradients.Rad_Flux_Grad[k][k2][k3] = kc[ii].Gradients.Rad_Flux_Grad[k][k2][k3];}}
            }
#endif
#ifdef RT_SOLVER_EXPLICIT
            for(int k=0;k<N_RT_FREQ_BINS;k++) {
                local.Rad_E_gamma[k] = kc[ii].Rad_E_gamma_Pred[k];
                local.Rad_Kappa[k] = kc[ii].Rad_Kappa[k];
                local.RT_DiffusionCoeff[k] = rt_diffusion_coefficient(ii, k, kc);
#if defined(RT_EVOLVE_FLUX) || defined(HYDRO_SPH)
                local.ET[k] = kc[ii].ET[k];
#endif
#ifdef RT_EVOLVE_FLUX
                local.Rad_Flux[k] = kc[ii].Rad_Flux_Pred[k];
#endif
#if defined(RT_EVOLVE_INTENSITIES)
                for(int k2=0;k2<N_RT_INTENSITY_BINS;k2++) {local.Rad_Intensity_Pred[k][k2] = kc[ii].Rad_Intensity_Pred[k][k2];}
#endif
            }
#ifdef RT_INFRARED
            local.Radiation_Temperature = kc[ii].Radiation_Temperature;
#endif
#endif
#ifdef COSMIC_RAY_FLUID
            if constexpr (!SkipCrFlux) {
                for(int k=0;k<N_CR_PARTICLE_BINS;k++) {
                    local.CosmicRayDiffusionCoeff[k] = kc[ii].CosmicRayDiffusionCoeff[k];
                    local.CosmicRayFlux[k] = kc[ii].CosmicRayFluxPred[k];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                    for(int k2=0;k2<2;k2++) {local.CosmicRayAlfvenEnergy[k][k2] = kc[ii].CosmicRayAlfvenEnergyPred[k][k2];}
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
                    local.CR_number_to_energy_ratio[k] = CR_return_flux_number_to_energy_ratio(ii, k, kc);
#endif
                }
            }
#endif
        }
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)
        local.CompositionType = kc[ii].CompositionType;
#endif
#ifdef EOS_ELASTIC
        local.RecentYieldMemory = kc[ii].RecentYieldMemory;
        if constexpr (!UseCompactGeom) {
            for(int k=0;k<3;k++) {for(int k2=0;k2<3;k2++) {local.Elastic_Stress_Tensor[k][k2] = kc[ii].Elastic_Stress_Tensor_Pred[k][k2];}}
#ifdef EOS_ELASTIC_MELT
            local.StrengthFraction = kc[ii].StrengthFractionPred;
#endif
        }
#endif
        if constexpr (!UseCompactGeom) {
#if defined(EOS_DAMAGE_POROSITY) && ((EOS_DAMAGE_POROSITY) & 1)
            local.Damage = kc[ii].Damage;
#endif
#ifdef GALSF_SUBGRID_WINDS
            local.DelayTime = kc[ii].DelayTime;
#endif
        }

        /* Initialize output and workspace */
        LocalOut out;
        memset(&out, 0, sizeof(out));
        struct kernel_hydra kernel;
        memset(&kernel, 0, sizeof(kernel));
        struct Conserved_var_Riemann Fluxes;

        kernel.h_i = local.KernelRadius;
        kernel.sound_i = local.SoundSpeed;
        kernel.spec_egy_u_i = local.InternalEnergyPred;
        out.MaxSignalVel = kernel.sound_i; /* must match hydro_evaluate.h line 82 */
#ifdef MAGNETIC
        {
            double fac_magnetic_pressure_loc = 1.0 / All.cf_atime; /* B*B*fac = pressure units */
            kernel.b2_i = local.BPred.norm_sq(); /* raw B^2, without fac_magnetic_pressure */
            kernel.alfven2_i = kernel.b2_i * fac_magnetic_pressure_loc / local.Density;
            kernel.alfven2_i = DMIN(kernel.alfven2_i, 1000. * kernel.sound_i * kernel.sound_i);
        }
#endif

        /* Precompute row-invariant geometry once per active particle */
        const auto row_precomp = hydro_row_precomp_init<SkipCrFlux>(local);

        const int64_t pair_shift = pair_starts ? pair_starts[aa] - offsets[aa] : 0;
        /* Accumulate over symmetric neighbors */
        for(int64_t idx = offsets[aa]; idx < offsets[aa + 1]; idx++)
        {
            struct transport_substep_pair_geom *geom_slot =
                (pair_mode == HYDRO_PAIR_SUBSTEP_FIRST && kgeom != nullptr && idx < kgeom_pairs)
                ? &kgeom[idx] : nullptr;
            if(geom_slot) {geom_slot->Face_Area_Norm = 0.0;} /* sentinel before any possible skip */
            int j = neighbors[idx + pair_shift];
#ifdef HYDRO_MULTIFLUID
            if(!same_lagrangian_fluid_id(kp[ii].FluidType, kp[j].FluidType)) {continue;} /* different fluids exchange no fluxes, as in the hydro pass */
#endif
            hydro_accumulate_neighbor<IsSubstep, false, SkipCrFlux>(local, out, kernel, Fluxes, j,
                                      local.dt_hydrostep_i, kp, kc,
                                      kTimeBinActiveMask, kNeedWakeup, kWakeupDirty,
                                      pair_mode, kvsig ? &kvsig[idx] : nullptr,
                                      row_precomp, geom_slot, kp_write);
        }

        /* Store output for this particle */
        if(kdirect_out) {
            if constexpr (!UseCompactGeom) {
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_ENERGY)
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    double val = out.Dt_Rad_E_gamma[kf];
#if defined(TRANSPORT_SUBCYCLE) && defined(RT_RAD_PRESSURE_FORCES)
                    val += kc_write[ii].Dt_Rad_E_gamma_Work[kf];
#endif
                    kc_write[ii].Dt_Rad_E_gamma[kf] = val;
                }
#elif defined(TRANSPORT_SUBCYCLE) && defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_ENERGY)
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {kc_write[ii].Dt_Rad_E_gamma[kf] = kc_write[ii].Dt_Rad_E_gamma_Work[kf];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {kc_write[ii].Dt_Rad_Flux[kf] = out.Dt_Rad_Flux[kf];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
                kc_write[ii].Dt_Rad_E_gamma_T_weighted_IR = out.Dt_Rad_E_gamma_T_weighted_IR;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_INTENSITIES)
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {for(int k_dir = 0; k_dir < N_RT_INTENSITY_BINS; k_dir++) {kc_write[ii].Dt_Rad_Intensity[kf][k_dir] = out.Dt_Rad_Intensity[kf][k_dir];}}
#endif
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) for(int km = 0; km < 9; km++) {kc_write[ii].CBE_Rad_moments_dt[kf][kb][km] = out.CBE_Rad_moments_dt[kf][kb][km];}
#ifdef RT_INFRARED
                for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {kc_write[ii].CBE_Rad_IR_S_dt[kb] = out.CBE_Rad_IR_S_dt[kb];}
#endif
#endif
#ifdef COSMIC_RAY_FLUID
                if constexpr (!SkipCrFlux) {
                    for(int kb = 0; kb < N_CR_PARTICLE_BINS; kb++) {
                        double cr_dt = out.DtCosmicRayEnergy[kb];
#if defined(TRANSPORT_SUBCYCLE) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_EVOLVE_SPECTRUM)
                        cr_dt += kc_write[ii].DtCosmicRayEnergy_StreamingLoss[kb];
#endif
                        kc_write[ii].DtCosmicRayEnergy[kb] = cr_dt;
#if defined(CRFLUID_EVOLVE_SPECTRUM)
                        kc_write[ii].DtCosmicRay_Number_in_Bin[kb] = out.DtCosmicRay_Number_in_Bin[kb];
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                        for(int kAlf = 0; kAlf < 2; kAlf++) {kc_write[ii].DtCosmicRayAlfvenEnergy[kb][kAlf] = out.DtCosmicRayAlfvenEnergy[kb][kAlf];}
#endif
                    }
                }
#endif
            }
        } else {
            if constexpr (UseCompactGeom) {
                memset(&kout[aa], 0, sizeof(kout[aa]));
                kout[aa].MaxSignalVel = out.MaxSignalVel;
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
                kout[aa].MaxKineticEnergyNgb = out.MaxKineticEnergyNgb;
#endif
#ifdef EOS_ELASTIC
                kout[aa].ElasticFaceSignalSum = out.ElasticFaceSignalSum;
#endif
            } else {
                kout[aa] = out;
            }
        }
    }
};

void hydro_evaluate_gpu(struct particle_data *P_host, struct gas_cell_data *CellP_host,
                        int num_total, int *active_indices_host, int num_active,
                        int64_t *csr_offsets_host, int *csr_neighbors_host, int64_t csr_total_pairs,
                        void *out_host_void, int substep_mode, double *substep_vsig,
                        struct transport_substep_pair_geom *substep_geom, int64_t substep_geom_pairs,
                        struct transport_level_rows levels, int direct_cellp_out, int run_on_host,
                        bool (*after_geom_cb)(void *) = nullptr, void *after_geom_ctx = nullptr)
{
    g_hydro_eval_last_call_had_wakeup = 1;   /* conservative until this call confirms zero wakeups */
    const int64_t *host_pair_starts = nullptr;
#ifdef TRANSPORT_SUBCYCLE
    if(substep_mode != HYDRO_PAIR_HYDRO_PASS) {host_pair_starts = transport_subcycle_pair_starts();}
    auto ensure_host_rows = [&]() -> bool {
        if(num_active > 0 && !active_indices_host) {
            if(!transport_subcycle_require_host_rows() || !gizmo_sym_active_indices) {return false;}
            active_indices_host = gizmo_sym_active_indices;
            csr_offsets_host    = gizmo_sym_csr_offsets();
            host_pair_starts    = transport_subcycle_pair_starts();
        }
        return true;
    };
#endif
    const bool exec_on_host = (run_on_host != 0 && gizmo_gpu_default_space_is_host() == 0);
    if(exec_on_host) {
#ifdef TRANSPORT_SUBCYCLE
        if(substep_mode != HYDRO_PAIR_HYDRO_PASS) {transport_subcycle_gpu_finish_setup();}
#endif
        hydro_substep_wakeup_zero_drain_if_pending();
    }
    if(!exec_on_host) {
        try {
            GIZMO_GPU_ENSURE_ALL_FRESH();
        } catch(...) {
            try {
                Kokkos::fence(g_hydro_eval_all_recover_lbl);
            } catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "hydro_evaluate_gpu: All-mirror sync recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(7716,
                "hydro_evaluate_gpu: All-mirror synchronization failed",
                __FILE__, __LINE__, __FUNCTION__);
            return;
        }
    }
    struct hydro_data_out *out_host = (struct hydro_data_out *)out_host_void;
#if defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(TRANSPORT_SUBCYCLE)
    const bool use_cached_kernel = (substep_mode == HYDRO_PAIR_SUBSTEP_LATER && substep_geom != nullptr && csr_total_pairs <= substep_geom_pairs);
#else
    const bool use_cached_kernel = false;
#endif
#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    const bool use_first_compact_kernel = (!exec_on_host
                                           && substep_mode == HYDRO_PAIR_SUBSTEP_FIRST
                                           && substep_vsig == nullptr
                                           && gizmo_gpu_default_space_is_host() == 0
                                           && g_substep_dev_csr_active
                                           && g_substep_dev_cells_active
                                           && g_substep_first_geom_active
                                           && g_substep_dev_cells_packed
                                           && num_active <= g_substep_dev_csr_rows
                                           && csr_total_pairs <= g_substep_dev_csr_pairs
                                           && num_active <= g_substep_dev_out_rows);
#else
    const bool use_first_compact_kernel = false;
#endif
    const bool use_direct_cellp = (direct_cellp_out != 0);
    const bool direct_cellp_allowed = use_cached_kernel || use_first_compact_kernel
        || (substep_mode != HYDRO_PAIR_HYDRO_PASS && (gizmo_particle_storage_device_reads_in_place() || exec_on_host));
    if(use_direct_cellp && !direct_cellp_allowed) {
        gizmo_request_controlled_stop(7716,
            "hydro_evaluate_gpu: direct_cellp_out requested without active cached-geometry or in-place substep kernel",
            __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    if(!use_direct_cellp && out_host == nullptr && num_active > 0) {
        gizmo_request_controlled_stop(7716,
            "hydro_evaluate_gpu: null out_host on non-direct hydro evaluation path",
            __FILE__, __LINE__, __FUNCTION__);
        return;
    }

#ifdef TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
    /* Fast path for sub-step 0 (HYDRO_PAIR_SUBSTEP_FIRST) under explicit M1 RT without CR:
     * computes exact face geometry + cached substep_geom + RT fluxes entirely in device HBM
     * without running the MHD Riemann solver over XNACK CellP. Only rows that actually touch
     * an inactive neighbor j (which can receive wakeups) run a sparse wakeup-only Riemann pass. */
    if(use_first_compact_kernel) {
        /* Pre-allocate all first-pass fence labels BEFORE any async wakeup fills, kernel
         * launch, or readbacks so OOM never frees in-flight buffers or throws during recovery. */
        std::string first_k_lbl, first_out_lbl, first_err_lbl;
        try {
            first_k_lbl.assign("hydro_substep_first_compact_kernel");
            first_out_lbl.assign("hydro_substep_first_out_dl");
            first_err_lbl.assign("hydro_substep_first_compact_recover");
        } catch(...) {
            gizmo_request_controlled_stop(90009001,
                "hydro_evaluate_gpu: could not allocate fence labels for first-pass compact pass",
                __FILE__, __LINE__, __FUNCTION__);
            hydro_substep_first_geom_release(false, /*already_fenced=*/false, /*free_dev_geom=*/true, /*free_wakeup=*/true);
            return;
        }
        auto fail_first_compact = [&](const char *msg) {
            try {
                Kokkos::fence(first_err_lbl);
                g_substep_wakeup_zero_pending = 0;
            } catch(const std::exception &re) {
                char fmsg[256];
                snprintf(fmsg, sizeof(fmsg), "%s (recovery fence failed: %s)", msg, re.what());
                gizmo_fatal_hard_exit_reviewed(90009004, fmsg, __FILE__, __LINE__, __FUNCTION__);
            } catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009004, "hydro_substep_first_compact: recovery fence failed",
                                               __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(90009001, msg, __FILE__, __LINE__, __FUNCTION__);
            hydro_substep_first_geom_release(false, /*already_fenced=*/true, /*free_dev_geom=*/true, /*free_wakeup=*/true);
        };
        auto finish_wakeup_cleanup = [&](bool force_free) {
            g_substep_first_wakeup_live = 0;
            g_substep_first_wakeup_inflight = 0;
            if(force_free || hydro_substep_first_wakeup_dev_bytes() > GIZMO_SUBSTEP_WAKEUP_RETAIN_CAP_BYTES) {
                hydro_substep_first_geom_release(false, /*already_fenced=*/true, /*free_dev_geom=*/false, /*free_wakeup=*/true);
            }
            if(g_substep_first_host_row_wakeup
               && (size_t)g_substep_first_host_row_wakeup_cap * sizeof(unsigned char) > GIZMO_SUBSTEP_WAKEUP_RETAIN_CAP_BYTES) {
                if(g_substep_first_host_row_wakeup_pinned) {gizmo_gpu_free_pinned_host(g_substep_first_host_row_wakeup);}
                else                                       {free(g_substep_first_host_row_wakeup);}
                g_substep_first_host_row_wakeup = nullptr;
                g_substep_first_host_row_wakeup_pinned = 0;
                g_substep_first_host_row_wakeup_cap = 0;
            }
        };
        int any_wakeup_host = 0;
        int resident_wake_count = 0;
        const bool compact_wake_rows = gizmo_particle_storage_device_reads_in_place()
            && P_host == P && CellP_host == CellP && g_substep_first_wk_rows_cap > num_active;
        const bool prefer_device_wakeup = compact_wake_rows && (!active_indices_host || !csr_neighbors_host);
        const int wakeup_device_min = prefer_device_wakeup ? 1 : g_substep_host_wakeup_limit;
        const bool chain_wakeup_replay = compact_wake_rows && g_substep_first_host_any_wakeup_pinned
            && (prefer_device_wakeup || num_active >= g_substep_host_wakeup_limit);
        bool wakeup_replayed = false;
        bool wakeup_all_rows_fallback = false;
        bool first_kernel_fenced = false;
        std::vector<int> wakeup_rows;
        const uint64_t tb_active_mask = hydro_pack_timebin_active_mask(TimeBinActive);
        if(num_active > 0) {
            const bool check_wakeup = (g_substep_first_any_inactive_local != 0);
            unsigned char *d_row_wakeup = g_substep_first_row_wakeup;
            int *d_any_wakeup = g_substep_first_any_wakeup;

            /* Guard async wakeup fills, kernel launch, async scalar/output D2H, single fence,
             * and error-check in one scope on all backends so exceptions never escape or free
             * in-flight wakeup buffers. */
            const bool defer_out_dl = (g_substep_defer_out_dl != 0 && use_direct_cellp);
            const bool scatter_on_device = !defer_out_dl && use_direct_cellp
                && gizmo_particle_storage_device_reads_in_place() && P_host == P && CellP_host == CellP;
            if(!defer_out_dl && !scatter_on_device && !hydro_substep_ensure_host_out(num_active)) {
                gizmo_request_controlled_stop(90009001,
                    "hydro_evaluate_gpu: first-pass host output staging allocation failed",
                    __FILE__, __LINE__, __FUNCTION__);
                hydro_substep_first_geom_release(false, /*already_fenced=*/false, /*free_dev_geom=*/true, /*free_wakeup=*/true);
                return;
            }
            const bool out_dl_batched = !defer_out_dl && !scatter_on_device && g_substep_host_out_pinned != 0;
            const bool drop_geom_after = (hydro_substep_dev_pool_total_bytes() > GIZMO_SUBSTEP_DEV_POOL_CAP_BYTES);
            const bool can_defer_first_fence = (defer_out_dl && !check_wakeup && !drop_geom_after);
            int first_err = 0;
            try {
                Kokkos::DefaultExecutionSpace exec;
                if(check_wakeup) {
                    g_substep_first_wakeup_inflight = 1;
                    Kokkos::View<unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> v_rw(d_row_wakeup, (size_t)num_active);
                    Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> v_aw(d_any_wakeup, 1);
                    Kokkos::deep_copy(exec, v_rw, (unsigned char)0);
                    Kokkos::deep_copy(exec, v_aw, 0);
                }
                if(substep_geom) {
                    if(check_wakeup) {
                        hydro_substep_launch_first_flux<true, true>(exec, first_k_lbl, num_active, substep_geom, substep_geom_pairs, levels, tb_active_mask);
                    } else {
                        hydro_substep_launch_first_flux<true, false>(exec, first_k_lbl, num_active, substep_geom, substep_geom_pairs, levels, tb_active_mask);
                    }
                } else if(check_wakeup) {
                    hydro_substep_launch_first_flux<false, true>(exec, first_k_lbl, num_active, nullptr, 0, levels, tb_active_mask);
                } else {
                    hydro_substep_launch_first_flux<false, false>(exec, first_k_lbl, num_active, nullptr, 0, levels, tb_active_mask);
                }
                int *wake_result = d_any_wakeup;
                if(check_wakeup && compact_wake_rows) {
                    int *row_ids = g_substep_first_wk_rows;
                    wake_result = row_ids + num_active;
                    Kokkos::parallel_scan("tsub_first_wakeup_rows", Kokkos::RangePolicy<>(exec, 0, num_active + 1),
                        KOKKOS_LAMBDA(int aa, int &before, bool final) {
                            if(aa == num_active) {
                                if(final) {row_ids[aa] = before;}
                            } else if(*d_any_wakeup && d_row_wakeup[aa]) {
                                if(final) {row_ids[before] = aa;}
                                ++before;
                            }
                        });
                }
                if(check_wakeup && chain_wakeup_replay) {
                    // The count selects the same host/device crossover as the host fallback.
                    // The replay consumes the scan's device worklist and writes in-place wakeups.
                    using U = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                    using DevInt = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, U>;
                    using HostInt = Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, U>;
                    Kokkos::deep_copy(exec, DevInt(d_any_wakeup, 1), 0);
                    Kokkos::parallel_for(g_substep_first_wk_kernel_lbl,
                        TransportWakeupPolicy(exec, 0, num_active),
                        TransportWakeupReplay{transport_substep_device_offsets(), g_substep_dev_pair_starts,
                            transport_substep_device_neighbors(), transport_substep_device_active(),
                            g_substep_first_wk_rows, wake_result, P_host, CellP_host,
                            tb_active_mask, d_any_wakeup, wakeup_sidecar_device_view(), levels, wakeup_device_min});
                    Kokkos::deep_copy(exec,
                        HostInt(g_substep_first_host_any_wakeup + g_substep_host_wakeup_limit, 1),
                        DevInt(d_any_wakeup, 1));
                }
                if(scatter_on_device) {
                    const int *active = transport_substep_device_active();
                    const transport_substep_out *kout_c = g_substep_dev_out;
                    const particle_data *p = P_host;
                    gas_cell_data *c = CellP_host;
                    Kokkos::parallel_for("tsub_first_scatter_rates", Kokkos::RangePolicy<>(exec, 0, num_active),
                        KOKKOS_LAMBDA(int aa) {
                            const int i = active[aa];
                            if(p[i].Type != 0 || !(p[i].Mass > 0)) {return;}
                            const auto &tout = kout_c[aa];
#if defined(RT_EVOLVE_ENERGY)
                            for(int k = 0; k < N_RT_FREQ_BINS; k++) {
#ifdef RT_RAD_PRESSURE_FORCES
                                c[i].Dt_Rad_E_gamma[k] = tout.Dt_Rad_E_gamma[k] + c[i].Dt_Rad_E_gamma_Work[k];
#else
                                c[i].Dt_Rad_E_gamma[k] = tout.Dt_Rad_E_gamma[k];
#endif
                            }
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                            for(int k = 0; k < N_RT_FREQ_BINS; k++) {c[i].Dt_Rad_Flux[k] = tout.Dt_Rad_Flux[k];}
#endif
#if defined(RT_INFRARED)
                            c[i].Dt_Rad_E_gamma_T_weighted_IR = tout.Dt_Rad_E_gamma_T_weighted_IR;
#endif
                        });
                }
                if(out_dl_batched) {
                    Kokkos::View<struct transport_substep_out *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_v(g_substep_host_out, (size_t)num_active);
                    Kokkos::View<const struct transport_substep_out *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d_v(g_substep_dev_out, (size_t)num_active);
                    Kokkos::deep_copy(exec, h_v, d_v);
                }
                if(check_wakeup) {
                    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> v_aw_c(wake_result, 1);
                    if(g_substep_first_host_any_wakeup_pinned) {
                        Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_aw(g_substep_first_host_any_wakeup, 1);
                        Kokkos::deep_copy(exec, h_aw, v_aw_c);
                        if(compact_wake_rows && !(chain_wakeup_replay && wakeup_device_min <= 1)) {
                            const int n_small = std::min(num_active, g_substep_host_wakeup_limit - 1);
                            const int *count = wake_result;
                            const int *ids = g_substep_first_wk_rows;
                            int *host_ids = g_substep_first_host_any_wakeup + 1;
                            static_assert(Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace,
                                GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible,
                                "wakeup host window requires mapped pinned memory");
                            Kokkos::parallel_for("tsub_first_wakeup_host_window", Kokkos::RangePolicy<>(exec, 0, n_small),
                                KOKKOS_LAMBDA(int w) {
                                    if(*count < wakeup_device_min && w < *count) {
                                        host_ids[w] = ids[w];
                                    }
                                });
                        }
                    } else {
                        Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_aw(g_substep_first_host_any_wakeup, 1);
                        Kokkos::deep_copy(exec, h_aw, v_aw_c);
                    }
                }
                if(can_defer_first_fence) {
                    /* Chain directly into HBM kick(0) on the same in-order stream; kick(0) / next fence
                     * owns device completion and calls hydro_substep_dev_cache_check_deferred_error()
                     * to consume this TU's device sentinel after execution finishes. Check only for an
                     * immediate launch error here without prematurely consuming the sentinel. */
                    g_substep_dev_out_inflight = 1;
                    g_substep_first_geom_inflight = 1;
                    if(GizmoGpuEvent::error_pending()) {
                        exec.fence(first_k_lbl);
                        first_kernel_fenced = true;
                        g_substep_wakeup_zero_pending = 0;
                        g_substep_dev_out_inflight = 0;
                        g_substep_first_geom_inflight = 0;
                        first_err = gizmo_gpu_check_last_error("hydro_substep_first_compact_kernel", num_active);
                    }
                } else {
                    exec.fence(first_k_lbl);
                    first_kernel_fenced = true;
                    g_substep_wakeup_zero_pending = 0;
                    g_substep_first_wakeup_inflight = 0;
                    g_substep_first_geom_inflight = 0;
                    g_substep_dev_out_inflight = 0;
                    first_err = gizmo_gpu_check_last_error("hydro_substep_first_compact_kernel", num_active);
                }
            } catch(const std::exception &e) {
                char msg[256];
                snprintf(msg, sizeof(msg), "hydro_substep_first_compact_kernel failed: %s", e.what());
                fail_first_compact(msg);
                return;
            } catch(...) {
                fail_first_compact("hydro_substep_first_compact_kernel raised an unknown exception");
                return;
            }
            if(first_err != 0 || gizmo_controlled_stop_local_reason() != NULL) {
                hydro_substep_first_geom_release(false, /*already_fenced=*/first_kernel_fenced, /*free_dev_geom=*/true, /*free_wakeup=*/true);
                return;
            }

            if(defer_out_dl || scatter_on_device || out_dl_batched) {
                /* Rates have a device consumer or completed the batched host copy. */
            } else {
                try {
                    gizmo_gpu_copy_to_host(g_substep_host_out, g_substep_dev_out,
                                           (size_t)num_active * sizeof(struct transport_substep_out));
                } catch(...) {
                    fail_first_compact("hydro_evaluate_gpu: first-pass output readback failed");
                    return;
                }
            }
            if(check_wakeup) {
                any_wakeup_host = *g_substep_first_host_any_wakeup;
                if(compact_wake_rows && any_wakeup_host >= wakeup_device_min) {
                    if(chain_wakeup_replay) {
                        const int wake = g_substep_first_host_any_wakeup[g_substep_host_wakeup_limit];
                        if(wake) {NeedToWakeupParticles_local = 1;}
                        g_hydro_eval_last_call_had_wakeup = (wake != 0);
                        wakeup_replayed = true;
                    } else {
                        resident_wake_count = any_wakeup_host;
                    }
                } else if(compact_wake_rows && any_wakeup_host > 0) {
                    // Keep the existing host Riemann backend for the small wakeup set.
                    try {
                        if(g_substep_first_host_any_wakeup_pinned) {
                            const int *ids = g_substep_first_host_any_wakeup + 1;
                            wakeup_rows.assign(ids, ids + any_wakeup_host);
                        } else {
                            wakeup_rows.resize((size_t)any_wakeup_host);
                        }
                        if(!g_substep_first_host_any_wakeup_pinned && !gizmo_gpu_copy_from_device_staged(wakeup_rows.data(), g_substep_first_wk_rows,
                                                              wakeup_rows.size() * sizeof(int))) {
                            fail_first_compact("hydro_evaluate_gpu: wakeup row index readback failed");
                            return;
                        }
                    } catch(const std::bad_alloc &) {
                        wakeup_rows.clear();
                        wakeup_all_rows_fallback = true;
                    }
                } else if(any_wakeup_host != 0) {
                    if(!g_substep_first_host_row_wakeup || g_substep_first_host_row_wakeup_cap < num_active) {
                        if(g_substep_first_host_row_wakeup) {
                            if(g_substep_first_host_row_wakeup_pinned) {gizmo_gpu_free_pinned_host(g_substep_first_host_row_wakeup);}
                            else                                       {free(g_substep_first_host_row_wakeup);}
                            g_substep_first_host_row_wakeup = nullptr;
                            g_substep_first_host_row_wakeup_pinned = 0;
                            g_substep_first_host_row_wakeup_cap = 0;
                        }
                        const size_t rw_bytes = (size_t)num_active * sizeof(unsigned char);
                        if(rw_bytes <= GIZMO_SUBSTEP_WAKEUP_RETAIN_CAP_BYTES) {
                            g_substep_first_host_row_wakeup = (unsigned char *) gizmo_gpu_alloc_pinned_host(rw_bytes, "tsub_first_hrow_wk");
                            if(g_substep_first_host_row_wakeup) {
                                g_substep_first_host_row_wakeup_pinned = 1;
                                g_substep_first_host_row_wakeup_cap = num_active;
                            }
                        }
                        if(!g_substep_first_host_row_wakeup) {
                            g_substep_first_host_row_wakeup = (unsigned char *) malloc(rw_bytes);
                            if(g_substep_first_host_row_wakeup) {
                                g_substep_first_host_row_wakeup_pinned = 0;
                                g_substep_first_host_row_wakeup_cap = num_active;
                            } else {
                                wakeup_rows.clear();
                                wakeup_all_rows_fallback = true;
                            }
                        }
                    }
                    if(!wakeup_all_rows_fallback) {
                        try {
                            Kokkos::DefaultExecutionSpace exec;
                            Kokkos::View<const unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d_rw(d_row_wakeup, (size_t)num_active);
                            if(g_substep_first_host_row_wakeup_pinned) {
                                Kokkos::View<unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_rw(g_substep_first_host_row_wakeup, (size_t)num_active);
                                Kokkos::deep_copy(exec, h_rw, d_rw);
                            } else {
                                Kokkos::View<unsigned char *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_rw(g_substep_first_host_row_wakeup, (size_t)num_active);
                                Kokkos::deep_copy(exec, h_rw, d_rw);
                            }
                            exec.fence(first_out_lbl);
                        } catch(...) {
                            fail_first_compact("hydro_evaluate_gpu: first-pass wakeup row readback failed");
                            return;
                        }
                        try {
                            const unsigned char *h_rw_ptr = g_substep_first_host_row_wakeup;
                            wakeup_rows.reserve((size_t)num_active / 8 + 16);
                            for(int aa = 0; aa < num_active; aa++) {
                                if(h_rw_ptr[aa]) {wakeup_rows.push_back(aa);}
                            }
                        } catch(const std::bad_alloc &) {
                            wakeup_rows.clear();
                            wakeup_all_rows_fallback = true;
                        }
                    }
                }
            }
            if(defer_out_dl || scatter_on_device) {
                /* The kick consumes device output or the rates are already in CellP. */
            } else if(use_direct_cellp) {
#ifdef TRANSPORT_SUBCYCLE
                if(!ensure_host_rows()) {
                    fail_first_compact("hydro_evaluate_gpu: host rows unavailable for direct CellP scatter");
                    return;
                }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, num_active))
#endif
                for(int aa = 0; aa < num_active; aa++) {
                    const int ii = active_indices_host[aa];
                    if(P_host[ii].Type != 0 || !(P_host[ii].Mass > 0)) {continue;}
                    const struct transport_substep_out &tout = g_substep_host_out[aa];
#if defined(RT_EVOLVE_ENERGY)
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {
#ifdef RT_RAD_PRESSURE_FORCES
                        CellP_host[ii].Dt_Rad_E_gamma[k] = tout.Dt_Rad_E_gamma[k] + CellP_host[ii].Dt_Rad_E_gamma_Work[k];
#else
                        CellP_host[ii].Dt_Rad_E_gamma[k] = tout.Dt_Rad_E_gamma[k];
#endif
                    }
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {CellP_host[ii].Dt_Rad_Flux[k] = tout.Dt_Rad_Flux[k];}
#endif
#if defined(RT_INFRARED)
                    CellP_host[ii].Dt_Rad_E_gamma_T_weighted_IR = tout.Dt_Rad_E_gamma_T_weighted_IR;
#endif
                }
            } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, num_active))
#endif
                for(int aa = 0; aa < num_active; aa++) {
                    const struct transport_substep_out &tout = g_substep_host_out[aa];
                    struct hydro_data_out &dst = out_host[aa];
#if defined(RT_EVOLVE_ENERGY)
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {dst.Dt_Rad_E_gamma[k] = tout.Dt_Rad_E_gamma[k];}
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {dst.Dt_Rad_Flux[k] = tout.Dt_Rad_Flux[k];}
#endif
#if defined(RT_INFRARED)
                    dst.Dt_Rad_E_gamma_T_weighted_IR = tout.Dt_Rad_E_gamma_T_weighted_IR;
#endif
                }
            }
        }
        /* Keep wakeup buffers live (trim-protected) across the sparse wakeup pass below;
         * only drop g_substep_dev_geom_cells here if the combined HBM pool exceeds its cap. */
        {
            const bool drop_geom_now = (hydro_substep_dev_pool_total_bytes() > GIZMO_SUBSTEP_DEV_POOL_CAP_BYTES);
            hydro_substep_first_geom_release(wakeup_all_rows_fallback, /*already_fenced=*/first_kernel_fenced,
                                             /*free_dev_geom=*/drop_geom_now, /*free_wakeup=*/false);
        }

        /* Sparse wakeup-only Riemann pass for rows that actually touched an inactive neighbor j.
         * Preserves bit-for-bit identical P[j].wakeup and NeedToWakeupParticles_local. */
        if(wakeup_all_rows_fallback || !wakeup_rows.empty() || resident_wake_count > 0) {
            hydro_substep_wakeup_zero_drain_if_pending();
            const int n_wake = wakeup_all_rows_fallback ? num_active
                : (resident_wake_count > 0 ? resident_wake_count : (int)wakeup_rows.size());

            if(wakeup_all_rows_fallback) {
                if(csr_total_pairs > 0 && !csr_neighbors_host) {
                    if(!gizmo_sym_ensure_host_csr()) {finish_wakeup_cleanup(true); return;}
                    csr_neighbors_host = gizmo_sym_neighbor_list.neighbors;
                }
#ifdef TRANSPORT_SUBCYCLE
                if(!ensure_host_rows()) {finish_wakeup_cleanup(true); return;}
#endif
                int need_wakeup_host = 0;
                const struct transport_level_rows klevels = levels;
                constexpr int WK_CHUNK = 4096;
                unsigned char wk_chunk[WK_CHUNK];
                for(int base = 0; base < num_active; ) {
                    const int cnt = ((num_active - base) < WK_CHUNK) ? (num_active - base) : WK_CHUNK;
                    try {
                        gizmo_gpu_copy_to_host(wk_chunk, g_substep_first_row_wakeup + base, (size_t)cnt * sizeof(unsigned char));
                    } catch(...) {
                        fail_first_compact("hydro_evaluate_gpu: chunked wakeup row readback failed");
                        return;
                    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) reduction(|:need_wakeup_host) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, cnt))
#endif
                    for(int k = 0; k < cnt; k++) {
                        if(!wk_chunk[k]) {continue;}
                        int local_nw = 0;
                        eval_transport_wakeup_row(base + k, csr_offsets_host, csr_neighbors_host, active_indices_host, host_pair_starts,
                                        P_host, CellP_host, tb_active_mask, &local_nw, wakeup_sidecar_device_view(),
                                        transport_level_span_of_row(klevels, base + k));
                        if(local_nw) {need_wakeup_host |= 1;}
                    }
                    base += cnt;
                }
                if(need_wakeup_host) {NeedToWakeupParticles_local = 1;}
                g_hydro_eval_last_call_had_wakeup = need_wakeup_host ? 1 : 0;
                finish_wakeup_cleanup(/*force_free=*/false);
            } else if(resident_wake_count == 0 && n_wake < wakeup_device_min) {
                if(csr_total_pairs > 0 && !csr_neighbors_host) {
                    if(!gizmo_sym_ensure_host_csr()) {finish_wakeup_cleanup(true); return;}
                    csr_neighbors_host = gizmo_sym_neighbor_list.neighbors;
                }
#ifdef TRANSPORT_SUBCYCLE
                if(!ensure_host_rows()) {finish_wakeup_cleanup(true); return;}
#endif
                int need_wakeup_host = 0;
                const int *wk_ptr = wakeup_rows.data();
                const struct transport_level_rows klevels = levels;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) reduction(|:need_wakeup_host) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_wake))
#endif
                for(int w = 0; w < n_wake; w++) {
                    int local_nw = 0;
                    eval_transport_wakeup_row(wk_ptr[w], csr_offsets_host, csr_neighbors_host, active_indices_host, host_pair_starts,
                                    P_host, CellP_host, tb_active_mask, &local_nw, wakeup_sidecar_device_view(),
                                              transport_level_span_of_row(klevels, wk_ptr[w]));
                    if(local_nw) {need_wakeup_host |= 1;}
                }
                if(need_wakeup_host) {NeedToWakeupParticles_local = 1;}
                g_hydro_eval_last_call_had_wakeup = need_wakeup_host ? 1 : 0;
                finish_wakeup_cleanup(/*force_free=*/false);
            } else {
                gpu_particles_arena_set_site("density_gpu_hydro_wakeup");
                gpu_particles_arena_acquire(num_total, P_host, CellP_host);
                struct particle_data *P_gpu = gpu_particles_arena_P();
                struct gas_cell_data *CellP_gpu = gpu_particles_arena_CellP();
                /* Reuse persistent device TimeBinActive (already uploaded for substep 0),
                 * persistent device wakeup flag, and grow-only device row-index buffer —
                 * zero SharedSpace alloc/free per step. */
                if(!g_substep_first_wk_rows || g_substep_first_wk_rows_cap < n_wake) {
                    if(g_substep_first_wk_rows) {
                        gizmo_gpu_free_device_unfenced(g_substep_first_wk_rows);
                        g_substep_first_wk_rows = nullptr;
                        g_substep_first_wk_rows_cap = 0;
                    }
                    g_substep_first_wk_rows = (int *) gizmo_gpu_alloc_device((size_t)n_wake * sizeof(int), "tsub_wk_rows");
                    if(g_substep_first_wk_rows) {g_substep_first_wk_rows_cap = n_wake;}
                }
                int *d_wk_rows = g_substep_first_wk_rows;
                int *d_nw_s    = g_substep_first_any_wakeup;
                if(!d_wk_rows || !d_nw_s || !g_substep_first_host_any_wakeup) {
                    finish_wakeup_cleanup(/*force_free=*/true);
                    gpu_particles_arena_invalidate();
                    gizmo_request_controlled_stop(7717,
                        "hydro_evaluate_gpu: could not stage sparse sub-step 0 wakeup pass",
                        __FILE__, __LINE__, __FUNCTION__);
                    return;
                }
                if(resident_wake_count == 0
                   && !gizmo_gpu_copy_to_device_staged(d_wk_rows, wakeup_rows.data(), (size_t)n_wake * sizeof(int))) {
                    finish_wakeup_cleanup(/*force_free=*/true);
                    gpu_particles_arena_invalidate();
                    gizmo_request_controlled_stop(7717,
                        "hydro_evaluate_gpu: staged upload for sparse sub-step 0 wakeup pass failed",
                        __FILE__, __LINE__, __FUNCTION__);
                    return;
                }
                const int64_t *offsets   = transport_substep_device_offsets();
                const int64_t *pair_starts = g_substep_dev_pair_starts;
                const int     *neighbors = transport_substep_device_neighbors();
                const int     *active    = transport_substep_device_active();
                const int     *wk_rows   = d_wk_rows;
                const WakeupDirtyDeviceView kWakeupDirty = wakeup_sidecar_device_view();
                const struct transport_level_rows klevels = levels;
                int wk_launch_ok = 1;
                try {
                    GIZMO_GPU_ENSURE_ALL_FRESH();
                    Kokkos::DefaultExecutionSpace exec;
                    g_substep_first_wakeup_inflight = 1;
                    Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> v_nw(d_nw_s, 1);
                    Kokkos::deep_copy(exec, v_nw, 0);
                    Kokkos::parallel_for(g_substep_first_wk_kernel_lbl,
                        TransportWakeupPolicy(exec, 0, n_wake),
                        TransportWakeupReplay{offsets, pair_starts, neighbors, active, wk_rows, nullptr,
                            P_gpu, CellP_gpu, tb_active_mask, d_nw_s, kWakeupDirty, klevels, 0});
                    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> v_nw_c(d_nw_s, 1);
                    if(g_substep_first_host_any_wakeup_pinned) {
                        Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_nw(g_substep_first_host_any_wakeup, 1);
                        Kokkos::deep_copy(exec, h_nw, v_nw_c);
                    } else {
                        Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_nw(g_substep_first_host_any_wakeup, 1);
                        Kokkos::deep_copy(exec, h_nw, v_nw_c);
                    }
                    exec.fence(g_substep_first_wk_fence_lbl);
                    g_substep_first_wakeup_inflight = 0;
                } catch(...) {
                    wk_launch_ok = 0;
                    try {
                        Kokkos::fence(g_substep_release_recover_lbl);
                    } catch(...) {
                        gizmo_fatal_hard_exit_reviewed(90009003,
                            "hydro_evaluate_gpu: wakeup pass recovery fence failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                }
                const int wk_dev_err = gizmo_gpu_check_last_error("hydro_substep_wakeup_only_kernel", n_wake);
                if(!wk_launch_ok || wk_dev_err != 0) {
                    finish_wakeup_cleanup(/*force_free=*/true);
                    gpu_particles_arena_invalidate();
                    if(!wk_launch_ok) {
                        gizmo_request_controlled_stop(7717,
                            "hydro_evaluate_gpu: sparse sub-step 0 wakeup kernel launch/fence failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    return;
                }
                const int nw_host = *g_substep_first_host_any_wakeup;
                if(nw_host) {NeedToWakeupParticles_local = 1;}
                g_hydro_eval_last_call_had_wakeup = (nw_host != 0) ? 1 : 0;
                if(P_gpu != P_host) {
                    // A mirrored particle arena still needs the row IDs for host writeback.
                    if(resident_wake_count > 0) {
                        try {
                            wakeup_rows.resize((size_t)n_wake);
                            if(!gizmo_gpu_copy_from_device_staged(wakeup_rows.data(), d_wk_rows,
                                                                  wakeup_rows.size() * sizeof(int))) {
                                fail_first_compact("hydro_evaluate_gpu: wakeup row index readback failed");
                                return;
                            }
                        } catch(const std::bad_alloc &) {
                            fail_first_compact("hydro_evaluate_gpu: could not allocate host wakeup row IDs");
                            return;
                        }
                    }
                    if(csr_total_pairs > 0 && !csr_neighbors_host) {
                        if(!gizmo_sym_ensure_host_csr()) {finish_wakeup_cleanup(true); return;}
                        csr_neighbors_host = gizmo_sym_neighbor_list.neighbors;
                    }
#ifdef TRANSPORT_SUBCYCLE
                    if(!ensure_host_rows()) {finish_wakeup_cleanup(true); return;}
#endif
                    for(int w = 0; w < n_wake; w++) {
                        const int aa = wakeup_rows[w];
                        const int64_t len = csr_offsets_host[aa + 1] - csr_offsets_host[aa];
                        const int64_t start = host_pair_starts ? host_pair_starts[aa] : csr_offsets_host[aa];
                        for(int64_t idx = start; idx < start + len; idx++) {
                            const int j = csr_neighbors_host[idx];
                            if(!TimeBinActive[P_host[j].TimeBin]) {P_host[j].wakeup = P_gpu[j].wakeup;}
                        }
                    }
                }
                finish_wakeup_cleanup(/*force_free=*/false);
                gpu_particles_arena_invalidate();
            }
        } else {
            if(!wakeup_replayed) {g_hydro_eval_last_call_had_wakeup = 0;}
            finish_wakeup_cleanup(/*force_free=*/false);
        }
        return;
    }
#endif /* TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM */

#ifdef TRANSPORT_SUBSTEP_COMPACT_HBM
    /* Fast path for later cached-geometry transport sub-steps: reads ONLY device HBM
     * (frozen CSR + compact ~312 B cell snapshot + cached 48/64 B pair geometry) and writes
     * ONLY compact outputs in HBM, avoiding all arena acquisition and CellP XNACK traffic. */
    if(!exec_on_host && use_cached_kernel && gizmo_gpu_default_space_is_host() == 0
       && g_substep_dev_csr_active && g_substep_dev_cells_active && g_substep_dev_cells_packed
       && num_active <= g_substep_dev_csr_rows && csr_total_pairs <= g_substep_dev_csr_pairs
       && num_active <= g_substep_dev_out_rows) {
        if(num_active > 0) {
            const bool defer_dl = (g_substep_defer_out_dl != 0 && use_direct_cellp);
            auto recover_cached_substep = [&](const char *reason) {
                try {
                    Kokkos::fence(g_substep_release_recover_lbl);
                } catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "hydro_evaluate_gpu: cached substep recovery fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                g_substep_host_dyn_inflight = 0;
                gizmo_request_controlled_stop(7716, reason, __FILE__, __LINE__, __FUNCTION__);
            };
            if(defer_dl) {
                /* The next kick owns the stream fence and device-error check. */
                try {
                    hydro_substep_cached_launch_slice(Kokkos::DefaultExecutionSpace(), num_active, nullptr,
                                                      levels, substep_geom, substep_geom_pairs);
                } catch(...) {
                    recover_cached_substep("hydro_evaluate_gpu: deferred cached substep kernel launch failed");
                }
                return;
            }
            try {
                hydro_substep_cached_launch_slice(Kokkos::DefaultExecutionSpace(), num_active, nullptr,
                                                  levels, substep_geom, substep_geom_pairs);
                Kokkos::fence(g_substep_cached_fence_lbl);
                g_substep_dev_out_inflight = 0;
            } catch(...) {
                recover_cached_substep("hydro_evaluate_gpu: cached substep kernel launch/fence failed");
                return;
            }
            g_substep_host_dyn_inflight = 0;
            if(gizmo_gpu_check_last_error("hydro_substep_cached_compact_kernel", num_active) != 0) {return;}
            if(!hydro_substep_ensure_host_out(num_active)) {
                recover_cached_substep("hydro_evaluate_gpu: cached substep host output staging allocation failed");
                return;
            }
            try {
                if(g_substep_host_out_pinned) {
                    Kokkos::View<struct transport_substep_out *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_v(g_substep_host_out, (size_t)num_active);
                    Kokkos::View<const struct transport_substep_out *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d_v(g_substep_dev_out, (size_t)num_active);
                    Kokkos::DefaultExecutionSpace exec;
                    Kokkos::deep_copy(exec, h_v, d_v);
                    exec.fence(g_substep_out_dl_lbl);
                } else {
                    gizmo_gpu_copy_to_host(g_substep_host_out, g_substep_dev_out,
                                           (size_t)num_active * sizeof(struct transport_substep_out));
                }
            } catch(...) {
                recover_cached_substep("hydro_evaluate_gpu: cached substep output readback failed");
                return;
            }
            if(use_direct_cellp) {
#ifdef TRANSPORT_SUBCYCLE
                if(!ensure_host_rows()) {
                    recover_cached_substep("hydro_evaluate_gpu: host rows unavailable for cached CellP scatter");
                    return;
                }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, num_active))
#endif
                for(int aa = 0; aa < num_active; aa++) {
                    const int ii = active_indices_host[aa];
                    if(P_host[ii].Type != 0 || !(P_host[ii].Mass > 0)) {continue;}
                    const struct transport_substep_out &tout = g_substep_host_out[aa];
#if defined(RT_EVOLVE_ENERGY)
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {
#ifdef RT_RAD_PRESSURE_FORCES
                        CellP_host[ii].Dt_Rad_E_gamma[k] = tout.Dt_Rad_E_gamma[k] + CellP_host[ii].Dt_Rad_E_gamma_Work[k];
#else
                        CellP_host[ii].Dt_Rad_E_gamma[k] = tout.Dt_Rad_E_gamma[k];
#endif
                    }
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {CellP_host[ii].Dt_Rad_Flux[k] = tout.Dt_Rad_Flux[k];}
#endif
#if defined(RT_INFRARED)
                    CellP_host[ii].Dt_Rad_E_gamma_T_weighted_IR = tout.Dt_Rad_E_gamma_T_weighted_IR;
#endif
                }
            } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, num_active))
#endif
                for(int aa = 0; aa < num_active; aa++) {
                    const struct transport_substep_out &tout = g_substep_host_out[aa];
                    struct hydro_data_out &dst = out_host[aa];
#if defined(RT_EVOLVE_ENERGY)
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {dst.Dt_Rad_E_gamma[k] = tout.Dt_Rad_E_gamma[k];}
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {dst.Dt_Rad_Flux[k] = tout.Dt_Rad_Flux[k];}
#endif
#if defined(RT_INFRARED)
                    dst.Dt_Rad_E_gamma_T_weighted_IR = tout.Dt_Rad_E_gamma_T_weighted_IR;
#endif
                }
            }
        }
        return;
    }
#endif /* TRANSPORT_SUBSTEP_COMPACT_HBM */

    /* Persistent decomp-scoped arena (skipped when executing directly on host CPU). */
    struct particle_data *P_gpu = P_host;
    struct gas_cell_data *CellP_gpu = CellP_host;
    if(!exec_on_host) {
        gpu_particles_arena_set_site("density_gpu_hydro");
        gpu_particles_arena_acquire(num_total, P_host, CellP_host);
        P_gpu = gpu_particles_arena_P();
        CellP_gpu = gpu_particles_arena_CellP();
    }

#if defined(GALSF_ISMDUSTCHEM_MODEL)
    /* Pre-compute ISMDustChem passive scalar diffusion values on host.
     * return_ismdustchem_species_of_interest_for_diffusion_and_yields() reads
     * All.* grain tables not mirrored to All_dev, so it is not device-callable.
     * Staged before the neighbour list so that a refusal here has nothing to
     * release. The kernel reads it per active particle, so there is no version
     * of this call that proceeds without it. */
    double *d_ismdc = nullptr;
    const int n_ismdc = NUM_ISMDUSTCHEM_PASSIVE_SCALARS;
    if(n_ismdc > 0 && num_active > 0) {
#ifdef TRANSPORT_SUBCYCLE
        if(!ensure_host_rows()) {return;}
#endif
        double *ismdc_host = new double[(size_t)num_active * n_ismdc];
        for(int aa = 0; aa < num_active; aa++) {
            int ii = active_indices_host[aa];
            for(int ki = 0; ki < n_ismdc; ki++) {
                ismdc_host[aa * n_ismdc + ki] =
                    return_ismdustchem_species_of_interest_for_diffusion_and_yields(
                        ii, ISMDUSTCHEM_SPECIES_OFFSET_IN_METALLICITY + ki, 0, CellP_host);
            }
        }
        const size_t d_ismdc_bytes = (size_t)num_active * n_ismdc * sizeof(double);
        d_ismdc = (double *) gizmo_gpu_alloc_shared(d_ismdc_bytes, NULL);
        if(d_ismdc) {memcpy(d_ismdc, ismdc_host, d_ismdc_bytes);}
        delete[] ismdc_host;
        if(!d_ismdc) {
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "hydro_evaluate_gpu: could not stage the dust-chemistry diffusion "
                     "species (%.1f MB) for %d active particles; the hydro forces are "
                     "not computed",
                     (double) d_ismdc_bytes / (1024.0 * 1024.0), num_active);
            gizmo_request_controlled_stop(7714, msg, __FILE__, __LINE__, __FUNCTION__);
            return;
        }
    }
#endif

    /* Copy CSR neighbor list to SharedSpace (offsets 64-bit; neighbor values int),
     * plus TimeBinActive, the wakeup flag and the output array. On host-default
     * execution spaces (OpenMP / Serial), Kokkos::parallel_for executes directly
     * on host pointers so we zero-copy alias the caller arrays and avoid 6
     * SharedSpace allocations + memcpys per sub-step. */
    const bool host_zero_copy = (gizmo_gpu_default_space_is_host() != 0) || exec_on_host;
    const bool need_wakeup_stage = (substep_mode != HYDRO_PAIR_SUBSTEP_LATER);
#ifdef TRANSPORT_SUBCYCLE
    const bool use_dev_csr = (!host_zero_copy && (substep_mode == HYDRO_PAIR_SUBSTEP_LATER || substep_mode == HYDRO_PAIR_SUBSTEP_FIRST)
                              && g_substep_dev_csr_active
                              && num_active <= g_substep_dev_csr_rows
                              && csr_total_pairs <= g_substep_dev_csr_pairs);
#else
    const bool use_dev_csr = false;
#endif
    if(!use_dev_csr && csr_total_pairs > 0 && !csr_neighbors_host) {
        if(!gizmo_sym_ensure_host_csr()) {return;}
        csr_neighbors_host = gizmo_sym_neighbor_list.neighbors;
    }
#ifdef TRANSPORT_SUBCYCLE
    if((host_zero_copy || !use_dev_csr) && !ensure_host_rows()) {return;}
#endif
    const int64_t *pair_starts = nullptr;
    int64_t *d_offsets = nullptr;
    int *d_neighbors = nullptr;
    int *d_active = nullptr;
    const uint64_t kTimeBinActiveMask = need_wakeup_stage
        ? hydro_pack_timebin_active_mask(TimeBinActive)
        : HYDRO_TIMEBIN_ALL_ACTIVE_MASK;
    int *d_NeedToWakeup = nullptr;
    struct hydro_data_out *d_out = nullptr;
    int need_wakeup_host = 0;
    bool wakeup_from_pool = false;
    HydroEvalWkInUseGuard wk_guard;

    if(host_zero_copy) {
        pair_starts = host_pair_starts;
        d_offsets = csr_offsets_host;
        d_neighbors = csr_neighbors_host;
        d_active = active_indices_host;
        d_NeedToWakeup = need_wakeup_stage ? &need_wakeup_host : nullptr;
        d_out = use_direct_cellp ? nullptr : out_host;
    } else {
        const size_t d_offsets_bytes   = (size_t)(num_active + 1) * sizeof(int64_t);
        const size_t d_neighbors_bytes = (size_t)((csr_total_pairs > 0) ? csr_total_pairs : 1) * sizeof(int);
        const size_t d_active_bytes    = (size_t)((num_active > 0) ? num_active : 1) * sizeof(int);
        const size_t d_out_bytes       = use_direct_cellp ? 0 : (size_t)((num_active > 0) ? num_active : 1) * sizeof(struct hydro_data_out);
#ifdef TRANSPORT_SUBCYCLE
        if(use_dev_csr) {
            pair_starts = g_substep_dev_pair_starts;
            d_offsets   = transport_substep_device_offsets();
            d_neighbors = transport_substep_device_neighbors();
            d_active    = transport_substep_device_active();
        } else
#endif
        {
            d_offsets   = (int64_t *) gizmo_gpu_alloc_shared(d_offsets_bytes, NULL);
            d_neighbors = (int *)     gizmo_gpu_alloc_shared(d_neighbors_bytes, NULL);
            d_active    = (int *)     gizmo_gpu_alloc_shared(d_active_bytes, NULL);
        }
        if(need_wakeup_stage) {
            wk_guard.engage();
            if(!g_hydro_eval_wk_dev) {g_hydro_eval_wk_dev = (int *) gizmo_gpu_alloc_device(sizeof(int), "hydro_eval_wk_dev");}
            if(!g_hydro_eval_wk_pin) {g_hydro_eval_wk_pin = (int *) gizmo_gpu_alloc_pinned_host(sizeof(int), "hydro_eval_wk_pin");}
            if(g_hydro_eval_wk_dev && g_hydro_eval_wk_pin) {
                d_NeedToWakeup = g_hydro_eval_wk_dev;
                wakeup_from_pool = true;
            } else {
                d_NeedToWakeup = (int *) gizmo_gpu_alloc_shared(sizeof(int), NULL);
            }
        }
        if(!use_direct_cellp) {
            d_out = (struct hydro_data_out *) gizmo_gpu_alloc_shared(d_out_bytes, NULL);
        }
        if((!use_dev_csr && (!d_offsets || !d_neighbors || !d_active)) || (!use_direct_cellp && !d_out)
           || (need_wakeup_stage && !d_NeedToWakeup)) {
            if(d_out)           {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_out);}
            if(!wakeup_from_pool) {
                if(d_NeedToWakeup)  {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_NeedToWakeup);}
            }
            if(!use_dev_csr) {
                if(d_active)        {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_active);}
                if(d_neighbors)     {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_neighbors);}
                if(d_offsets)       {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_offsets);}
            }
#if defined(GALSF_ISMDUSTCHEM_MODEL)
            if(d_ismdc)         {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_ismdc);}
#endif
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "hydro_evaluate_gpu: could not stage the neighbour list and outputs "
                     "(%.1f MB) for %d active particles; the hydro forces are not computed",
                     (double)((use_dev_csr ? 0 : (d_offsets_bytes + d_neighbors_bytes + d_active_bytes))
                              + (need_wakeup_stage ? sizeof(int) : 0)
                              + d_out_bytes) / (1024.0 * 1024.0),
                     num_active);
            gizmo_request_controlled_stop(7714, msg, __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        if(!use_dev_csr) {
            memcpy(d_offsets, csr_offsets_host, (size_t)(num_active + 1) * sizeof(int64_t));
            hydro_copy_csr_neighbors(d_neighbors, csr_neighbors_host, csr_offsets_host,
                                     host_pair_starts, num_active, csr_total_pairs);
            if(num_active > 0) {memcpy(d_active, active_indices_host, (size_t)num_active * sizeof(int));}
        }
        if(need_wakeup_stage) {
            if(wakeup_from_pool) {
                *g_hydro_eval_wk_pin = 0;
            } else {
                *d_NeedToWakeup = 0;
            }
        }
    }

    PRINT_STATUS("  GPU hydro: %d active, %lld pairs", num_active, (long long)csr_total_pairs);

    bool eval_ok = true;

    /* GPU hydro force kernel */
    {
        int64_t *offsets = d_offsets;
        int *neighbors = d_neighbors;
        int *active = d_active;
        struct particle_data *kp = P_gpu;
        struct gas_cell_data *kc = CellP_gpu;
        struct particle_data *kp_write = P_gpu;
        struct gas_cell_data *kc_write = CellP_gpu;
        struct hydro_data_out *kout = d_out;
        int *kNeedWakeup = d_NeedToWakeup;
        const int kmode = substep_mode;
        double *kvsig = substep_vsig;
        struct transport_substep_pair_geom *kgeom = substep_geom;
        const int64_t kgeom_pairs = substep_geom_pairs;
        const struct transport_level_rows klevels = levels;
        const WakeupDirtyDeviceView kWakeupDirty = wakeup_sidecar_device_view();   /* global UVM sidecar; kernel marks on wakeup */
#if defined(GALSF_ISMDUSTCHEM_MODEL)
        double *ismdc = d_ismdc;
        const int ismdc_n = n_ismdc;
#endif

#if defined(TRANSPORT_SUBCYCLE) && defined(KOKKOS_ENABLE_CUDA)
        TsubHbmInUseGuard tsub_hbm_guard{&g_tsub_hbm_in_use};
        if(substep_mode != HYDRO_PAIR_HYDRO_PASS) {
            const int full_act_n = use_dev_csr ? g_substep_dev_csr_rows : num_active;
            const int64_t full_pair_n = use_dev_csr ? g_substep_dev_csr_pairs : csr_total_pairs;
            tsub_hbm_prepare_read_mirror(host_zero_copy, num_total, num_active, csr_total_pairs,
                                         All.Transport_Subcycle_N,
                                         use_dev_csr, full_act_n, full_pair_n,
                                         d_active, d_neighbors,
                                         P_gpu, CellP_gpu, &kp, &kc);
        }
#endif

#if defined(HYDRO_PAIR_SUBSTEP_CACHED_GEOM) && defined(TRANSPORT_SUBCYCLE)
        if(use_cached_kernel) {
            const bool kdirect_out = use_direct_cellp;
            const double k_inv_a3inv = 1.0 / All.cf_a3inv;
            const double k_inv_atime = 1.0 / All.cf_atime;
#ifdef TSUB_CR_BIN_CACHED_GPU
            if(!exec_on_host && !host_zero_copy) {
                if(num_active > 0) {
                    try {
                        Kokkos::DefaultExecutionSpace exec;
                        auto launch_cr_pass = [&](const int *orig_rows_ptr, int n_rows_pass,
                                                  const unsigned char *has_ghost_ptr, unsigned char filt_mode) {
                            if(n_rows_pass <= 0) {return;}
                            const int64_t n_flat = (int64_t)n_rows_pass * N_CR_PARTICLE_BINS;
                            bool used_team = false;
                            if constexpr (TSUB_CR_TEAM_SIZE > 1) {
                                if(n_flat <= TSUB_CR_TEAM_MAX_LEAGUE) {
                                    const HydroSubstepCachedCrBinTeam cr_team_body{
                                        offsets, pair_starts, neighbors, active, kp, kc, kc_write, kout,
                                        kgeom, kgeom_pairs, klevels, k_inv_a3inv, k_inv_atime, kdirect_out,
                                        orig_rows_ptr, has_ghost_ptr, filt_mode
                                    };
                                    TsubCrBinTeamPolicy policy(exec, (int)n_flat, TSUB_CR_TEAM_SIZE);
                                    policy.set_scratch_size(0, Kokkos::PerTeam(HydroSubstepCachedCrBinTeam::shmem_bytes()));
                                    Kokkos::parallel_for("hydro_substep_cached_cr_bin", policy, cr_team_body);
                                    used_team = true;
                                }
                            }
                            if(!used_team) {
                                const HydroSubstepCachedCrBin cr_cached_body{
                                    offsets, pair_starts, neighbors, active, kp, kc, kc_write, kout,
                                    kgeom, kgeom_pairs, klevels, k_inv_a3inv, k_inv_atime, kdirect_out,
                                    orig_rows_ptr, has_ghost_ptr, filt_mode
                                };
                                Kokkos::parallel_for("hydro_substep_cached_cr_bin",
                                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<int64_t>>(
                                        exec, 0, n_flat),
                                    cr_cached_body);
                            }
                        };

                        if(after_geom_cb != nullptr) {
                            TsubGradRowSplitInUseGuard row_split_guard(&g_tsub_grad_row_split_in_use);
                            const int *d_int_rows = nullptr, *d_bnd_rows = nullptr;
                            const unsigned char *d_has_ghost = nullptr;
                            int n_int = 0, n_bnd = 0;
                            const int full_rows_avail = use_dev_csr ? g_substep_dev_csr_rows : num_active;
                            const bool can_split = (kc == CellP_gpu)
                                && tsub_grad_row_split_prepare(exec, num_active, full_rows_avail,
                                                               offsets, pair_starts, neighbors,
                                                               &d_int_rows, &n_int, &d_bnd_rows, &n_bnd,
                                                               &d_has_ghost);
                            if(can_split) {
                                if(d_has_ghost != nullptr) {
                                    launch_cr_pass(nullptr, num_active, d_has_ghost, 1u);
                                    ghost_refresh_stride_plan_progress_async();
                                    const bool cb_ok = after_geom_cb(after_geom_ctx);
                                    if(!cb_ok) {
                                        exec.fence("tsub_grad_int_abort_fence");
                                        transport_substep_async_note_fenced();
                                        eval_ok = false;
                                    } else {
                                        launch_cr_pass(nullptr, num_active, d_has_ghost, 2u);
                                    }
                                } else {
                                    if(n_int > 0) {launch_cr_pass(d_int_rows, n_int, nullptr, 0u);}
                                    ghost_refresh_stride_plan_progress_async();
                                    const bool cb_ok = after_geom_cb(after_geom_ctx);
                                    if(!cb_ok) {
                                        if(n_int > 0) {
                                            exec.fence("tsub_grad_int_abort_fence");
                                            transport_substep_async_note_fenced();
                                        }
                                        eval_ok = false;
                                    } else if(n_bnd > 0) {launch_cr_pass(d_bnd_rows, n_bnd, nullptr, 0u);}
                                }
                            } else {
                                if(!after_geom_cb(after_geom_ctx)) {eval_ok = false;}
                                else {launch_cr_pass(nullptr, num_active, nullptr, 0u);}
                            }
                        } else {
                            launch_cr_pass(nullptr, num_active, nullptr, 0u);
                        }
                        if(eval_ok) {
                            const bool can_defer_cached_fence = kdirect_out && !wakeup_from_pool
                                && (d_NeedToWakeup == nullptr) && use_dev_csr
                                && gizmo_particle_storage_device_reads_in_place()
                                && P_gpu == P_host && CellP_gpu == CellP_host
#ifdef KOKKOS_ENABLE_CUDA
                                && (kp == P_gpu && kc == CellP_gpu)
#endif
                                ;
                            if(can_defer_cached_fence) {
                                if(tsub_check_launch_error_unfenced("hydro_substep_cached_cr_bin", num_active)) {eval_ok = false;}
                                transport_substep_async_note_pending();
                            } else {
                                exec.fence("hydro_substep_cached_cr_bin_fence");
                                transport_substep_async_note_fenced();
                                if(gizmo_gpu_check_last_error("hydro_substep_cached_cr_bin", num_active, -1)) {eval_ok = false;}
                            }
                        }
                    } catch(...) {
                        eval_ok = false;
                        try { Kokkos::fence("hydro_substep_cached_cr_bin_recover"); }
                        catch(...) {
                            gizmo_fatal_hard_exit_reviewed(90009003,
                                "hydro_evaluate_gpu: hydro_substep_cached_cr_bin recovery fence failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                        gizmo_request_controlled_stop(90009001,
                            "hydro_evaluate_gpu: hydro_substep_cached_cr_bin kernel failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                }
            } else
#endif
            {
            const bool host_dynamic = (gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long)num_active) != 0);
            auto cached_body_host = KOKKOS_LAMBDA(int aa) {
                int ii = active[aa];
                struct transport_substep_local local;
                local.Mass = kp[ii].Mass;
                const bool valid_i = (local.Mass > 0 && kc[ii].Density > 0);
                const double V_i = valid_i ? ((double)local.Mass / (double)kc[ii].Density) : 0.0;
                const double V_i_phys = V_i * k_inv_a3inv;
                const double inv_V_i_phys = valid_i ? (All.cf_a3inv * (double)kc[ii].Density / (double)local.Mass) : 0.0;
                local.dt_hydrostep_i = get_particle_timestep_in_physical(ii, kp);
                local.dt_hydrostep_i *= (double)transport_level_span_of_row(klevels, aa);
#if defined(RT_SOLVER_EXPLICIT) && defined(SHEARING_BOX)
                local.Pos = kp[ii].Pos;
#endif
#ifdef RT_SOLVER_EXPLICIT
                local.Vel = kc[ii].VelPred;
#ifdef SINK_WIND_SPAWN
                local.ConditionNumber = kc[ii].ConditionNumber;
#ifdef MHD_CONSTRAINED_GRADIENT
                if(kc[ii].FlagForConstrainedGradients == 0) {local.ConditionNumber *= -1;}
#endif
#endif
                for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                    local.Rad_E_gamma[k] = kc[ii].Rad_E_gamma_Pred[k];
                    local.RT_DiffusionCoeff[k] = rt_diffusion_coefficient(ii, k, kc);
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    local.ET[k] = kc[ii].ET[k];
#endif
                    local.Rad_Flux[k] = kc[ii].Rad_Flux_Pred[k];
                }
#ifdef RT_INFRARED
                local.Radiation_Temperature = kc[ii].Radiation_Temperature;
#endif
#endif
#ifdef COSMIC_RAY_FLUID
                for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
                    local.CosmicRayScalar[k] = Get_Gas_CosmicRayPressure(ii, k, kc) * All.cf_a3inv;
                    local.CosmicRayDiffusionCoeff[k] = kc[ii].CosmicRayDiffusionCoeff[k];
                    local.CosmicRayFluxPhys[k] = kc[ii].CosmicRayFluxPred[k] * inv_V_i_phys;
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                    for(int ka = 0; ka < 2; ka++) {
                        local.CosmicRayAlfvenEnergy[k][ka] = kc[ii].CosmicRayAlfvenEnergyPred[k][ka];
                    }
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
                    local.CR_inv_gamma_m1[k] = 1.0 / (GAMMA_COSMICRAY(k) - 1.);
                    local.CR_number_to_energy_ratio[k] = CR_return_flux_number_to_energy_ratio(ii, k, kc);
#endif
                }
#endif

                struct transport_substep_out tout = {};
                if(valid_i) {
#if (NUMDIMS == 3)
                    const double Particle_Size_i = cbrt(V_i) * All.cf_atime;
#elif (NUMDIMS == 2)
                    const double Particle_Size_i = sqrt(V_i) * All.cf_atime;
#else
                    const double Particle_Size_i = V_i * All.cf_atime;
#endif
                    const int64_t pair_shift = pair_starts ? pair_starts[aa] - offsets[aa] : 0;
                    for(int64_t idx = offsets[aa]; idx < offsets[aa + 1]; idx++) {
                        if(idx >= kgeom_pairs) {continue;}
                        const struct transport_substep_pair_geom &g = kgeom[idx];
                        if(!(g.Face_Area_Norm > 0.0)) {continue;}
                        hydro_accumulate_neighbor_substep_cached(
                            local, tout, neighbors[idx + pair_shift], V_i, V_i_phys, inv_V_i_phys,
                            k_inv_a3inv, k_inv_atime, Particle_Size_i, g, kp, kc);
                    }
                }

                /* Store only the transport rate outputs consumed by transport_subcycle.cc */
                if(kdirect_out) {
                    if(kp[ii].Type == 0 && kp[ii].Mass > 0) {
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_ENERGY)
                        for(int k = 0; k < N_RT_FREQ_BINS; k++) {
#ifdef RT_RAD_PRESSURE_FORCES
                            kc_write[ii].Dt_Rad_E_gamma[k] = tout.Dt_Rad_E_gamma[k] + kc[ii].Dt_Rad_E_gamma_Work[k];
#else
                            kc_write[ii].Dt_Rad_E_gamma[k] = tout.Dt_Rad_E_gamma[k];
#endif
                        }
#elif defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_ENERGY)
                        for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                            kc_write[ii].Dt_Rad_E_gamma[k] = kc[ii].Dt_Rad_E_gamma_Work[k];
                        }
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                        for(int k = 0; k < N_RT_FREQ_BINS; k++) {kc_write[ii].Dt_Rad_Flux[k] = tout.Dt_Rad_Flux[k];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
                        kc_write[ii].Dt_Rad_E_gamma_T_weighted_IR = tout.Dt_Rad_E_gamma_T_weighted_IR;
#endif
#ifdef COSMIC_RAY_FLUID
                        for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_EVOLVE_SPECTRUM)
                            kc_write[ii].DtCosmicRayEnergy[k] = tout.DtCosmicRayEnergy[k] + kc[ii].DtCosmicRayEnergy_StreamingLoss[k];
#else
                            kc_write[ii].DtCosmicRayEnergy[k] = tout.DtCosmicRayEnergy[k];
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                            for(int ka = 0; ka < 2; ka++) {
                                kc_write[ii].DtCosmicRayAlfvenEnergy[k][ka] = tout.DtCosmicRayAlfvenEnergy[k][ka];
                            }
#endif
#if defined(CRFLUID_EVOLVE_SPECTRUM)
                            kc_write[ii].DtCosmicRay_Number_in_Bin[k] = tout.DtCosmicRay_Number_in_Bin[k];
#endif
                        }
#endif
                    }
                } else {
                    struct hydro_data_out &dst = kout[aa];
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_ENERGY)
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {dst.Dt_Rad_E_gamma[k] = tout.Dt_Rad_E_gamma[k];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {dst.Dt_Rad_Flux[k] = tout.Dt_Rad_Flux[k];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
                    dst.Dt_Rad_E_gamma_T_weighted_IR = tout.Dt_Rad_E_gamma_T_weighted_IR;
#endif
#ifdef COSMIC_RAY_FLUID
                    for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
                        dst.DtCosmicRayEnergy[k] = tout.DtCosmicRayEnergy[k];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                        for(int ka = 0; ka < 2; ka++) {
                            dst.DtCosmicRayAlfvenEnergy[k][ka] = tout.DtCosmicRayAlfvenEnergy[k][ka];
                        }
#endif
#if defined(CRFLUID_EVOLVE_SPECTRUM)
                        dst.DtCosmicRay_Number_in_Bin[k] = tout.DtCosmicRay_Number_in_Bin[k];
#endif
                    }
#endif
                    (void)dst;
                }
                (void)tout;
            };
            if(exec_on_host) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if(host_dynamic)
#endif
                for(int aa = 0; aa < num_active; aa++) {cached_body_host(aa);}
            } else {
                gizmo_gpu_kernel_launch_host_dynamic("hydro_substep_cached_kernel", num_active, host_dynamic, cached_body_host);
            }
            }
        } else
#endif /* HYDRO_PAIR_SUBSTEP_CACHED_GEOM */
        {
        const bool kdirect_out = use_direct_cellp;
#ifdef TSUB_CR_BIN_CACHED_GPU
        if(!exec_on_host && !host_zero_copy
           && substep_mode == HYDRO_PAIR_SUBSTEP_FIRST
           && kgeom != nullptr && csr_total_pairs <= kgeom_pairs) {
            if(num_active > 0) {
                const int64_t n_flat = (int64_t)num_active * N_CR_PARTICLE_BINS;
                try {
                    Kokkos::DefaultExecutionSpace exec;
                    if(wakeup_from_pool) {
                        Kokkos::deep_copy(exec,
                            Kokkos::View<int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                g_hydro_eval_wk_dev),
                            Kokkos::View<const int, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                g_hydro_eval_wk_pin));
                    }
                    bool used_geom_team = false;
                    if constexpr (TSUB_CR_TEAM_SIZE > 1) {
                        if(kdirect_out && (int64_t)num_active <= TSUB_CR_TEAM_MAX_LEAGUE) {
                            const HydroPairRowsGeomTeam geom_team_body{
                                offsets, pair_starts, neighbors, active, kp, kc, kp_write,
                                kTimeBinActiveMask, kNeedWakeup, kWakeupDirty, kmode, kvsig, kgeom, kgeom_pairs,
                                klevels
                            };
                            TsubCrGeomTeamPolicy geom_policy(exec, num_active, TSUB_CR_TEAM_SIZE);
                            geom_policy.set_scratch_size(0, Kokkos::PerTeam(HydroPairRowsGeomTeam::shmem_bytes()));
                            Kokkos::parallel_for("hydro_substep_first_geom_kernel", geom_policy, geom_team_body);
                            used_geom_team = true;
                        }
                    }
                    if(!used_geom_team) {
                        const HydroPairRows<true, true> hydro_geom_body{
                            offsets, pair_starts, neighbors, active, kp, kc, kp_write, kc_write, kout,
                            kTimeBinActiveMask, kNeedWakeup, kWakeupDirty, kmode, kvsig, kgeom, kgeom_pairs,
                            klevels, kdirect_out,
#if defined(GALSF_ISMDUSTCHEM_MODEL)
                            ismdc, ismdc_n,
#endif
                        };
#ifdef KOKKOS_ENABLE_HIP
                        using GeomFirstPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 1>>;
#else
                        using GeomFirstPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>;
#endif
                        Kokkos::parallel_for("hydro_substep_first_geom_kernel",
                            GeomFirstPolicy(exec, 0, num_active), hydro_geom_body);
                    }
                    bool geom_cb_ok = true;
                    if(after_geom_cb != nullptr) {
                        geom_cb_ok = after_geom_cb(after_geom_ctx);
                    }
                    if(geom_cb_ok) {
                    bool used_cr_team = false;
                    if constexpr (TSUB_CR_TEAM_SIZE > 1) {
                        if(n_flat <= TSUB_CR_TEAM_MAX_LEAGUE) {
                            const HydroSubstepCachedCrBinTeam cr_team_body{
                                offsets, pair_starts, neighbors, active, kp, kc, kc_write, kout,
                                kgeom, kgeom_pairs, klevels, 1.0 / All.cf_a3inv, 1.0 / All.cf_atime, kdirect_out,
                                nullptr
                            };
                            TsubCrBinTeamPolicy cr_policy(exec, (int)n_flat, TSUB_CR_TEAM_SIZE);
                            cr_policy.set_scratch_size(0, Kokkos::PerTeam(HydroSubstepCachedCrBinTeam::shmem_bytes()));
                            Kokkos::parallel_for("hydro_substep_first_cr_bin", cr_policy, cr_team_body);
                            used_cr_team = true;
                        }
                    }
                    if(!used_cr_team) {
                        const HydroSubstepCachedCrBin cr_flux_body{
                            offsets, pair_starts, neighbors, active, kp, kc, kc_write, kout,
                            kgeom, kgeom_pairs, klevels, 1.0 / All.cf_a3inv, 1.0 / All.cf_atime, kdirect_out,
                            nullptr
                        };
                        Kokkos::parallel_for("hydro_substep_first_cr_bin",
                            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<int64_t>>(
                                exec, 0, n_flat),
                            cr_flux_body);
                    }
                    } else {
                        eval_ok = false;
                    }
                    if(wakeup_from_pool) {
                        Kokkos::deep_copy(exec,
                            Kokkos::View<int, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                g_hydro_eval_wk_pin),
                            Kokkos::View<const int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                kNeedWakeup));
                    }
                    exec.fence("hydro_substep_first_cr_bin_fence");
                    g_substep_wakeup_zero_pending = 0;
                    if(gizmo_gpu_check_last_error("hydro_substep_first_cr_bin", num_active, -1)) {eval_ok = false;}
                } catch(...) {
                    eval_ok = false;
                    try { Kokkos::fence("hydro_substep_first_cr_bin_recover"); g_substep_wakeup_zero_pending = 0; }
                    catch(...) {
                        gizmo_fatal_hard_exit_reviewed(90009003,
                            "hydro_evaluate_gpu: hydro_substep_first_cr_bin recovery fence failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    gizmo_request_controlled_stop(90009001,
                        "hydro_evaluate_gpu: hydro_substep_first_cr_bin kernel failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
            }
        } else
#endif
        {
        /* Dispatch once per launch so transport rows compile out the hydro-only work. */
        auto launch_hydro = [&](auto substep) {
            constexpr bool IsSubstep = decltype(substep)::value;
            const HydroPairRows<IsSubstep> hydro_body{
                offsets, pair_starts, neighbors, active, kp, kc, kp_write, kc_write, kout,
                kTimeBinActiveMask, kNeedWakeup, kWakeupDirty, kmode, kvsig, kgeom, kgeom_pairs,
                klevels, kdirect_out,
#if defined(GALSF_ISMDUSTCHEM_MODEL)
                ismdc, ismdc_n,
#endif
            };
            if(exec_on_host) {
                const bool host_dynamic = (gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long)num_active) != 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if(host_dynamic)
#endif
                for(int aa = 0; aa < num_active; aa++) {hydro_body(aa);}
            } else if(!host_zero_copy) {
                if(num_active > 0) {
                    const char *kname = IsSubstep ? "hydro_substep_pair_kernel" : "hydro_kernel";
                    try {
                        const Kokkos::DefaultExecutionSpace exec;
                        if(wakeup_from_pool) {
                            Kokkos::deep_copy(exec,
                                Kokkos::View<int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                    g_hydro_eval_wk_dev),
                                Kokkos::View<const int, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                    g_hydro_eval_wk_pin));
                        }
#ifdef KOKKOS_ENABLE_HIP
                        if constexpr (sizeof(struct gas_cell_data) > 2048) {
                            Kokkos::parallel_for(kname, Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 1>>(exec, 0, num_active), hydro_body);
                        } else {
                            Kokkos::parallel_for(kname, Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, num_active), hydro_body);
                        }
#else
                        Kokkos::parallel_for(kname, Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, num_active), hydro_body);
#endif
                        if(wakeup_from_pool) {
                            Kokkos::deep_copy(exec,
                                Kokkos::View<int, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                    g_hydro_eval_wk_pin),
                                Kokkos::View<const int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                    kNeedWakeup));
                        }
                        exec.fence(IsSubstep ? "hydro_substep_pair_kernel_fence" : "hydro_kernel_fence");
                        g_substep_wakeup_zero_pending = 0;
                        if(gizmo_gpu_check_last_error(kname, num_active, -1)) {eval_ok = false;}
                    } catch(...) {
                        eval_ok = false;
                        try { Kokkos::fence("hydro_pair_kernel_recover"); g_substep_wakeup_zero_pending = 0; }
                        catch(...) {
                            gizmo_fatal_hard_exit_reviewed(90009003,
                                "hydro_evaluate_gpu: hydro pair kernel recovery fence failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                        gizmo_request_controlled_stop(90009001,
                            "hydro_evaluate_gpu: hydro pair kernel failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                }
            } else if constexpr (IsSubstep) {
                /* Transport sub-step rows are level-sorted with uneven per-row work;
                 * dynamic host scheduling balances them while the Morton-ordered
                 * hydro pass keeps static scheduling for L1/L2 spatial locality. */
                const bool host_dynamic = (gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long)num_active) != 0);
                gizmo_gpu_kernel_launch_host_dynamic("hydro_substep_pair_kernel", num_active, host_dynamic, hydro_body);
                g_substep_wakeup_zero_pending = 0;
            } else {
                gizmo_gpu_kernel_launch("hydro_kernel", num_active, hydro_body);
                g_substep_wakeup_zero_pending = 0;
            }
        };
#ifdef TRANSPORT_SUBCYCLE
        if(substep_mode != HYDRO_PAIR_HYDRO_PASS) {launch_hydro(std::true_type{});}
        else
#endif
        {launch_hydro(std::false_type{});}
        }
#if defined(TRANSPORT_SUBCYCLE) && defined(KOKKOS_ENABLE_CUDA)
        g_tsub_hbm_in_use = 0;
#endif
        }
    }

    /* Copy output back to host (already written in place on host zero-copy or direct CellP path) */
    if(eval_ok && !host_zero_copy && !use_direct_cellp && num_active > 0) {
        memcpy(out_host, d_out, (size_t)num_active * sizeof(struct hydro_data_out));
    }

    /* Copy wakeup flag back (fence above guarantees visibility before read/return) */
    if(eval_ok && d_NeedToWakeup) {
        const int wakeup_flag = wakeup_from_pool ? *g_hydro_eval_wk_pin : *d_NeedToWakeup;
        if(wakeup_flag) {NeedToWakeupParticles_local = 1;}
        g_hydro_eval_last_call_had_wakeup = (wakeup_flag != 0) ? 1 : 0;
    }

    /* SPARSE scatter (replaces former full-num_total loop). The kernel writes
     * only P_gpu[j].wakeup (atomic_max) — and only for j's that appear in the CSR neighbors[].
     * Skip when P_gpu aliases P_host directly (already updated in place). */
    if(eval_ok && substep_mode == HYDRO_PAIR_SUBSTEP_FIRST && P_gpu != P_host && g_hydro_eval_last_call_had_wakeup) {
        /* Compact the marked CSR targets on the device before touching P_gpu: on discrete HBM
         * systems P_gpu is device-only and must not be read by the host. */
        const int64_t pair_slots = (csr_total_pairs > 0) ? csr_total_pairs : 1;
        int64_t *d_wakeup_count = (int64_t *) gizmo_gpu_alloc_device(sizeof(int64_t), "hydro_wakeup_scatter_count");
        int *d_wakeup_index = d_wakeup_count ? (int *) gizmo_gpu_alloc_device((size_t)pair_slots * sizeof(int), "hydro_wakeup_scatter_index") : nullptr;
        int *d_wakeup_value = d_wakeup_index ? (int *) gizmo_gpu_alloc_device((size_t)pair_slots * sizeof(int), "hydro_wakeup_scatter_value") : nullptr;
        bool wakeup_scatter_ok = d_wakeup_count && d_wakeup_index && d_wakeup_value;
        int64_t n_wakeup = 0;
        const Kokkos::DefaultExecutionSpace wake_exec;
        try {
            if (wakeup_scatter_ok) {
                Kokkos::deep_copy(wake_exec,
                                  Kokkos::View<int64_t, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_wakeup_count),
                                  (int64_t)0);
                int64_t *offsets = d_offsets;
                int *neighbors = d_neighbors;
                const int64_t *row_starts = use_dev_csr ? pair_starts : nullptr;
                struct particle_data *particles = P_gpu;
                Kokkos::parallel_for("hydro_wakeup_compact", Kokkos::RangePolicy<>(wake_exec, 0, num_active),
                    KOKKOS_LAMBDA(const int aa) {
                        const int64_t row_begin = offsets[aa];
                        const int64_t row_end = offsets[aa + 1];
                        const int64_t pair_shift = row_starts ? row_starts[aa] - row_begin : 0;
                        for(int64_t idx = row_begin; idx < row_end; idx++) {
                            const int j = neighbors[idx + pair_shift];
                            const int wakeup = particles[j].wakeup;
                            if(wakeup != 0) {
                                const int64_t slot = Kokkos::atomic_fetch_add(d_wakeup_count, (int64_t)1);
                                if(slot >= 0 && slot < pair_slots) {
                                    d_wakeup_index[slot] = j;
                                    d_wakeup_value[slot] = wakeup;
                                }
                            }
                        }
                    });
                Kokkos::deep_copy(wake_exec,
                                  Kokkos::View<int64_t, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&n_wakeup),
                                  Kokkos::View<const int64_t, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_wakeup_count));
                wake_exec.fence("hydro_wakeup_compact");
                if(n_wakeup < 0 || n_wakeup > pair_slots) { wakeup_scatter_ok = false; }
                if(wakeup_scatter_ok && n_wakeup > 0) {
                    std::vector<int> wakeup_indices((size_t)n_wakeup);
                    std::vector<int> wakeup_values((size_t)n_wakeup);
                    Kokkos::deep_copy(wake_exec,
                                      Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(wakeup_indices.data(), (size_t)n_wakeup),
                                      Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_wakeup_index, (size_t)n_wakeup));
                    Kokkos::deep_copy(wake_exec,
                                      Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(wakeup_values.data(), (size_t)n_wakeup),
                                      Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_wakeup_value, (size_t)n_wakeup));
                    wake_exec.fence("hydro_wakeup_scatter_d2h");
                    for(int64_t k = 0; k < n_wakeup; k++) { P_host[wakeup_indices[(size_t)k]].wakeup = wakeup_values[(size_t)k]; }
                }
            }
        } catch(const std::exception &) {
            try { wake_exec.fence("hydro_wakeup_compact_err"); }
            catch(...) {}
            wakeup_scatter_ok = false;
        } catch(...) {
            wakeup_scatter_ok = false;
        }
        gizmo_gpu_free_device_unfenced(d_wakeup_value);
        gizmo_gpu_free_device_unfenced(d_wakeup_index);
        gizmo_gpu_free_device_unfenced(d_wakeup_count);
        if(!wakeup_scatter_ok) {
            gizmo_request_controlled_stop(7717, "hydro_evaluate_gpu: wakeup scatter extraction failed", __FILE__, __LINE__, __FUNCTION__);
        }
    }

    /* Cleanup SharedSpace (P/CellP owned by arena — do NOT free here). */
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    if(d_ismdc) { Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_ismdc); }
#endif
    if(!host_zero_copy) {
        if(d_out)           {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_out);}
        if(!wakeup_from_pool) {
            if(d_NeedToWakeup)  {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_NeedToWakeup);}
        }
        if(!use_dev_csr) {
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_active);
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_neighbors);
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_offsets);
        }
    }
    if(!exec_on_host) {gpu_particles_arena_invalidate();}

}

#ifdef TRANSPORT_GRADIENTS_DIRECT_FASTPATH
#ifdef TRANSPORT_GRADIENTS_FUSE_RT_KAPPAS_GPU
KOKKOS_INLINE_FUNCTION
static void transport_grad_rt_update_kappas_sync(int cell_idx, int update_gas_and_ir_kappas,
                                                 struct particle_data *kp,
                                                 struct gas_cell_data *kc,
                                                 struct gas_cell_data *kc_write)
{
    rt_update_kappas_for_cell(cell_idx, update_gas_and_ir_kappas, kp, kc);
    if(kc != kc_write) {
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {kc_write[cell_idx].Rad_Kappa[kf] = kc[cell_idx].Rad_Kappa[kf];}
#ifdef RT_INFRARED
        kc_write[cell_idx].Dust_Temperature      = kc[cell_idx].Dust_Temperature;
        kc_write[cell_idx].Radiation_Temperature = kc[cell_idx].Radiation_Temperature;
#endif
    }
}
#endif

#if defined(COSMIC_RAY_FLUID) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR) \
    && !defined(TRANSPORT_GRADIENTS_FUSE_RT_KAPPAS_GPU) && (N_CR_PARTICLE_BINS >= 4)
#define TSUB_CR_BIN_GRAD_GPU 1
struct TransportGradCrWeightsRows {
    const int64_t *offsets;
    const int64_t *pair_starts;
    const int *neighbors;
    const int *active;
    struct particle_data *kp;
    struct gas_cell_data *kc;
    struct gas_cell_data *kc_write;
    struct transport_grad_pair_weight *kweights;
    int64_t kweight_pairs;
    int k_update_ir_kappas;
    bool kdevice_opacity;

    KOKKOS_INLINE_FUNCTION
    void operator()(int aa) const
    {
        const int i = active[aa];
        const bool enabled = (kp[i].Mass > 0 && kc[i].Density > 0);
#if defined(RADTRANSFER)
        if(kdevice_opacity) {rt_update_kappas_for_cell(i, k_update_ir_kappas, kp, kc_write);}
#else
        (void)k_update_ir_kappas; (void)kdevice_opacity; (void)kc_write;
#endif
        if(kweights == nullptr || kweight_pairs <= 0) {return;}
        const int64_t row_beg = offsets[aa], row_end = offsets[aa + 1];
        if(!enabled) {
            for(int64_t idx = row_beg; idx < row_end; idx++) {
                if(idx < kweight_pairs) {kweights[idx].w[0] = kweights[idx].w[1] = kweights[idx].w[2] = 0.0;}
            }
            return;
        }
        const Vec3<MyDouble> pos_i = kp[i].Pos;
        const double h_i = kp[i].KernelRadius;
        const double h2_i = h_i * h_i;
        const int sph_gradients_flag_i = SHOULD_I_USE_SPH_GRADIENTS(kc[i].ConditionNumber);
        const int kernel_mode_i = sph_gradients_flag_i ? 0 : -1;
        double hinv = 0, hinv3 = 0, hinv4 = 0;
        if(h_i > 0) {kernel_hinv(h_i, &hinv, &hinv3, &hinv4);}
        const int64_t pair_shift = pair_starts ? (pair_starts[aa] - row_beg) : 0;
        for(int64_t idx = row_beg; idx < row_end; idx++) {
            if(idx >= kweight_pairs) {break;}
            kweights[idx].w[0] = kweights[idx].w[1] = kweights[idx].w[2] = 0.0;
            const int j = neighbors[idx + pair_shift];
#ifdef HYDRO_MULTIFLUID
            if(!same_lagrangian_fluid_id(kp[i].FluidType, kp[j].FluidType)) {continue;}
#endif
            struct kernel_GasGrad kernel;
            kernel.h_i = h_i;
            double r2 = 0, h_j = 0;
            if(!gradient_pair_separation(pos_i, &kernel, j, kp, kc, &r2, &h_j)) {continue;}
            if(r2 >= h2_i) {continue;}
            kernel.r = sqrt(r2);
            double u = kernel.r * hinv;
            kernel_main(u, hinv3, hinv4, &kernel.wk_i, &kernel.dwk_i, kernel_mode_i);
            const double wk = gradient_pair_weight(&kernel, sph_gradients_flag_i, kp[j].Mass);
            kweights[idx].w[0] = -wk * kernel.dp[0];
            kweights[idx].w[1] = -wk * kernel.dp[1];
            kweights[idx].w[2] = -wk * kernel.dp[2];
        }
    }
};

struct TransportGradCrBinRows {
    const int64_t *offsets;
    const int64_t *pair_starts;
    const int *neighbors;
    const int *active;
    struct particle_data *kp;
    struct gas_cell_data *kc;
    struct gas_cell_data *kc_write;
    const struct transport_grad_pair_weight *kweights;
    int64_t kweight_pairs;
    const int *row_map = nullptr;

    KOKKOS_INLINE_FUNCTION
    void operator()(int64_t flat_idx) const
    {
        const int slot = (int)(flat_idx / N_CR_PARTICLE_BINS);
        const int k    = (int)(flat_idx - (int64_t)slot * N_CR_PARTICLE_BINS);
        const int aa   = row_map ? row_map[slot] : slot;
        const int i    = active[aa];
        const bool enabled = (kp[i].Mass > 0 && kc[i].Density > 0);
        if(!enabled) {
            kc_write[i].Gradients.CosmicRayPressure[k] = {};
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED)
            kc_write[i].CosmicRayDiffusionCoeff[k] = 0;
            if(kc != kc_write) {kc[i].Gradients.CosmicRayPressure[k] = {};}
#endif
            return;
        }

        const int sph_gradients_flag_i = SHOULD_I_USE_SPH_GRADIENTS(kc[i].ConditionNumber);
        const int64_t row_beg = offsets[aa], row_end = offsets[aa + 1];
        const int64_t pair_shift = pair_starts ? (pair_starts[aa] - row_beg) : 0;

        const double cr_inv_vol_i = (kc[i].Mass > 0 && kc[i].Density > 0) ? (kc[i].Density / kc[i].Mass) : 0.0;
        const double gamma_cr_m1 = GAMMA_COSMICRAY(k) - 1.;
        const double ecr_i = kc[i].CosmicRayEnergyPred[k];
        const double local_pcr = (ecr_i > 0) ? (gamma_cr_m1 * ecr_i * cr_inv_vol_i) : 0.0;
        double g0 = 0.0, g1 = 0.0, g2 = 0.0;

        for(int64_t idx = row_beg; idx < row_end; idx++) {
            const double wx = kweights[idx].w[0];
            const double wy = kweights[idx].w[1];
            const double wz = kweights[idx].w[2];
            if(wx == 0.0 && wy == 0.0 && wz == 0.0) {continue;}
            const int j = neighbors[idx + pair_shift];

            const double cr_inv_vol_j = (kc[j].Mass > 0 && kc[j].Density > 0) ? (kc[j].Density / kc[j].Mass) : 0.0;
            const double ecr_j = kc[j].CosmicRayEnergyPred[k];
            const double pcr_j = (ecr_j > 0) ? (gamma_cr_m1 * ecr_j * cr_inv_vol_j) : 0.0;
            const double d = pcr_j - local_pcr;
            g0 += wx * d;
            g1 += wy * d;
            g2 += wz * d;
        }

        Vec3<MyDouble> gv = {{g0, g1, g2}};
        if(sph_gradients_flag_i) {
            const double sph_fac = (kc[i].Density > 0) ? ((double)kp[i].DrkernNgbFactor / (double)kc[i].Density) : 1.0;
            gv *= sph_fac;
        } else {
            gv = kc[i].NV_T.matvec(gv);
        }
        kc_write[i].Gradients.CosmicRayPressure[k] = gv;
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED)
        if(kc != kc_write) {kc[i].Gradients.CosmicRayPressure[k] = gv;}
#endif
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_SIMPLE_DEVICE)
        CR_assign_diffusion_coeff_simple_bin(i, k, kp, kc, kc_write);
#endif
    }
};

/* Neighbor-parallel TeamPolicy pair-weight and CR-bin gradient kernels (matching
 * HydroSubstepCachedCrBinTeam so high-degree M13 rows never stall a single lane). */
#ifndef TSUB_CR_BIN_CACHED_GPU
#if defined(KOKKOS_ENABLE_HIP)
static constexpr int TSUB_CR_TEAM_SIZE = 64;
using TsubCrBinTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 2>>;
#elif defined(KOKKOS_ENABLE_CUDA)
static constexpr int TSUB_CR_TEAM_SIZE = 32;
using TsubCrBinTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
#else
static constexpr int TSUB_CR_TEAM_SIZE = 1;
using TsubCrBinTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
#endif
static constexpr int64_t TSUB_CR_TEAM_MAX_LEAGUE = 16777216LL;
static_assert(TSUB_CR_TEAM_SIZE >= 1 && (TSUB_CR_TEAM_SIZE & (TSUB_CR_TEAM_SIZE - 1)) == 0,
              "TSUB_CR_TEAM_SIZE must be a power of two");
#endif

struct TransportGradCrWeightsTeam {
    const int64_t *offsets;
    const int64_t *pair_starts;
    const int *neighbors;
    const int *active;
    struct particle_data *kp;
    struct gas_cell_data *kc;
    struct gas_cell_data *kc_write;
    struct transport_grad_pair_weight *kweights;
    int64_t kweight_pairs;
    int k_update_ir_kappas;
    bool kdevice_opacity;

    struct Shared {
        Vec3<MyDouble> pos_i;
        double h_i, h2_i, hinv, hinv3, hinv4;
        int64_t row_beg, row_end, pair_shift;
        int i, sph_flag, kernel_mode, enabled;
    };

    static size_t shmem_bytes() { return sizeof(Shared) + alignof(Shared); }

    KOKKOS_INLINE_FUNCTION
    void operator()(const TsubCrBinTeamPolicy::member_type &team) const
    {
        auto &sh = *static_cast<Shared *>(
            team.team_scratch(0).get_shmem_aligned(sizeof(Shared), alignof(Shared)));
        const int lane = team.team_rank();
        const int tsz  = team.team_size();
        const int aa   = team.league_rank();
        if(lane == 0) {
            const int i = active[aa];
            sh.i = i;
            sh.enabled = (kp[i].Mass > 0 && kc[i].Density > 0) ? 1 : 0;
#if defined(RADTRANSFER)
            if(kdevice_opacity) {rt_update_kappas_for_cell(i, k_update_ir_kappas, kp, kc_write);}
#else
            (void)k_update_ir_kappas; (void)kdevice_opacity; (void)kc_write;
#endif
            sh.row_beg = offsets[aa];
            sh.row_end = offsets[aa + 1];
            sh.pair_shift = pair_starts ? (pair_starts[aa] - sh.row_beg) : 0;
            if(sh.enabled) {
                sh.pos_i = kp[i].Pos;
                sh.h_i = kp[i].KernelRadius;
                sh.h2_i = sh.h_i * sh.h_i;
                sh.sph_flag = SHOULD_I_USE_SPH_GRADIENTS(kc[i].ConditionNumber);
                sh.kernel_mode = sh.sph_flag ? 0 : -1;
                sh.hinv = sh.hinv3 = sh.hinv4 = 0.0;
                if(sh.h_i > 0) {kernel_hinv(sh.h_i, &sh.hinv, &sh.hinv3, &sh.hinv4);}
            }
        }
        team.team_barrier();
        if(kweights == nullptr || kweight_pairs <= 0) {return;}
        const int64_t end_lim = (sh.row_end < kweight_pairs) ? sh.row_end : kweight_pairs;
        if(!sh.enabled) {
            for(int64_t idx = sh.row_beg + lane; idx < end_lim; idx += tsz) {
                kweights[idx].w[0] = kweights[idx].w[1] = kweights[idx].w[2] = 0.0;
            }
            return;
        }
        const int i = sh.i;
        for(int64_t idx = sh.row_beg + lane; idx < end_lim; idx += tsz) {
            kweights[idx].w[0] = kweights[idx].w[1] = kweights[idx].w[2] = 0.0;
            const int j = neighbors[idx + sh.pair_shift];
#ifdef HYDRO_MULTIFLUID
            if(!same_lagrangian_fluid_id(kp[i].FluidType, kp[j].FluidType)) {continue;}
#endif
            struct kernel_GasGrad kernel;
            kernel.h_i = sh.h_i;
            double r2 = 0, h_j = 0;
            if(!gradient_pair_separation(sh.pos_i, &kernel, j, kp, kc, &r2, &h_j)) {continue;}
            if(r2 >= sh.h2_i) {continue;}
            kernel.r = sqrt(r2);
            const double u = kernel.r * sh.hinv;
            kernel_main(u, sh.hinv3, sh.hinv4, &kernel.wk_i, &kernel.dwk_i, sh.kernel_mode);
            const double wk = gradient_pair_weight(&kernel, sh.sph_flag, kp[j].Mass);
            kweights[idx].w[0] = -wk * kernel.dp[0];
            kweights[idx].w[1] = -wk * kernel.dp[1];
            kweights[idx].w[2] = -wk * kernel.dp[2];
        }
    }
};

struct TransportGradCrBinTeam {
    const int64_t *offsets;
    const int64_t *pair_starts;
    const int *neighbors;
    const int *active;
    struct particle_data *kp;
    struct gas_cell_data *kc;
    struct gas_cell_data *kc_write;
    const struct transport_grad_pair_weight *kweights;
    int64_t kweight_pairs;
    const int *row_map = nullptr;

    struct Shared {
        double local_pcr, gamma_cr_m1;
        int64_t row_beg, row_end, pair_shift;
        int i, k, enabled, sph_flag;
        double red0[TSUB_CR_TEAM_SIZE];
        double red1[TSUB_CR_TEAM_SIZE];
        double red2[TSUB_CR_TEAM_SIZE];
    };

    static size_t shmem_bytes() { return sizeof(Shared) + alignof(Shared); }

    KOKKOS_INLINE_FUNCTION
    void operator()(const TsubCrBinTeamPolicy::member_type &team) const
    {
        auto &sh = *static_cast<Shared *>(
            team.team_scratch(0).get_shmem_aligned(sizeof(Shared), alignof(Shared)));
        const int lane = team.team_rank();
        const int tsz  = team.team_size();
        if(lane == 0) {
            const int64_t flat_idx = (int64_t)team.league_rank();
            const int slot = (int)(flat_idx / N_CR_PARTICLE_BINS);
            const int k    = (int)(flat_idx - (int64_t)slot * N_CR_PARTICLE_BINS);
            const int aa   = row_map ? row_map[slot] : slot;
            const int i    = active[aa];
            sh.i = i; sh.k = k;
            sh.enabled = (kp[i].Mass > 0 && kc[i].Density > 0) ? 1 : 0;
            if(!sh.enabled) {
                kc_write[i].Gradients.CosmicRayPressure[k] = {};
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED)
                kc_write[i].CosmicRayDiffusionCoeff[k] = 0;
                if(kc != kc_write) {kc[i].Gradients.CosmicRayPressure[k] = {};}
#endif
            } else {
                sh.sph_flag = SHOULD_I_USE_SPH_GRADIENTS(kc[i].ConditionNumber);
                sh.row_beg = offsets[aa];
                sh.row_end = offsets[aa + 1];
                sh.pair_shift = pair_starts ? (pair_starts[aa] - sh.row_beg) : 0;
                const double cr_inv_vol_i = (kc[i].Mass > 0 && kc[i].Density > 0) ? (kc[i].Density / kc[i].Mass) : 0.0;
                sh.gamma_cr_m1 = GAMMA_COSMICRAY(k) - 1.;
                const double ecr_i = kc[i].CosmicRayEnergyPred[k];
                sh.local_pcr = (ecr_i > 0) ? (sh.gamma_cr_m1 * ecr_i * cr_inv_vol_i) : 0.0;
            }
        }
        team.team_barrier();
        if(!sh.enabled) {return;}

        double g0 = 0.0, g1 = 0.0, g2 = 0.0;
        const int k = sh.k;
        const double gamma_cr_m1 = sh.gamma_cr_m1;
        const double local_pcr = sh.local_pcr;
        const int64_t end_lim = (sh.row_end < kweight_pairs) ? sh.row_end : kweight_pairs;
        for(int64_t idx = sh.row_beg + lane; idx < end_lim; idx += tsz) {
            const double wx = kweights[idx].w[0];
            const double wy = kweights[idx].w[1];
            const double wz = kweights[idx].w[2];
            if(wx == 0.0 && wy == 0.0 && wz == 0.0) {continue;}
            const int j = neighbors[idx + sh.pair_shift];
            const double cr_inv_vol_j = (kc[j].Mass > 0 && kc[j].Density > 0) ? (kc[j].Density / kc[j].Mass) : 0.0;
            const double ecr_j = kc[j].CosmicRayEnergyPred[k];
            const double pcr_j = (ecr_j > 0) ? (gamma_cr_m1 * ecr_j * cr_inv_vol_j) : 0.0;
            const double d = pcr_j - local_pcr;
            g0 += wx * d;
            g1 += wy * d;
            g2 += wz * d;
        }
        sh.red0[lane] = g0;
        sh.red1[lane] = g1;
        sh.red2[lane] = g2;
        team.team_barrier();
        for(int s = TSUB_CR_TEAM_SIZE >> 1; s > 0; s >>= 1) {
            if(lane < s && lane + s < tsz) {
                sh.red0[lane] += sh.red0[lane + s];
                sh.red1[lane] += sh.red1[lane + s];
                sh.red2[lane] += sh.red2[lane + s];
            }
            team.team_barrier();
        }
        if(lane == 0) {
            const int i = sh.i;
            Vec3<MyDouble> gv = {{sh.red0[0], sh.red1[0], sh.red2[0]}};
            if(sh.sph_flag) {
                const double sph_fac = (kc[i].Density > 0) ? ((double)kp[i].DrkernNgbFactor / (double)kc[i].Density) : 1.0;
                gv *= sph_fac;
            } else {
                gv = kc[i].NV_T.matvec(gv);
            }
            kc_write[i].Gradients.CosmicRayPressure[k] = gv;
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED)
            if(kc != kc_write) {kc[i].Gradients.CosmicRayPressure[k] = gv;}
#endif
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_SIMPLE_DEVICE)
            CR_assign_diffusion_coeff_simple_bin(i, k, kp, kc, kc_write);
#endif
        }
    }
};

#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED) \
    && !defined(CRFLUID_DIFFUSION_SIMPLE_DEVICE)
struct TransportGradCrDiffFallbackRows {
    const int *active;
    struct particle_data *kp;
    struct gas_cell_data *kc;
    struct gas_cell_data *kc_write;
    const int *row_map = nullptr;

    KOKKOS_INLINE_FUNCTION
    void operator()(int slot) const
    {
        const int aa = row_map ? row_map[slot] : slot;
        const int i = active[aa];
        if(!(kp[i].Mass > 0 && kc[i].Density > 0)) {return;}
        CalculateAndAssign_CosmicRay_DiffusionAndStreamingCoefficients(i, kp, kc);
        if(kc != kc_write) {
            for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {kc_write[i].CosmicRayDiffusionCoeff[k] = kc[i].CosmicRayDiffusionCoeff[k];}
        }
    }
};
#endif
#endif /* TSUB_CR_BIN_GRAD_GPU */

#if defined(OTH_P0_SCOREBOARD) && defined(TSUB_CR_GPU_PIPELINE_ELIGIBLE) && defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS)
static unsigned long long cr_small_grad_cached_stream = 0, cr_small_grad_cached_fenced = 0;
static unsigned long long cr_small_grad_uncached_stream = 0, cr_small_grad_uncached_other = 0;

void transport_gradient_cr_small_route_report()
{
    printf("..tsub_cr_grad_small (rank0, cum calls with 0<rows<100000): cached_stream=%llu"
           " cached_fenced=%llu uncached_stream=%llu uncached_other=%llu\n",
           cr_small_grad_cached_stream, cr_small_grad_cached_fenced,
           cr_small_grad_uncached_stream, cr_small_grad_uncached_other);
}

static void note_cr_small_gradient(bool cached, bool stream)
{
    auto &count = cached ? (stream ? cr_small_grad_cached_stream : cr_small_grad_cached_fenced)
                         : (stream ? cr_small_grad_uncached_stream : cr_small_grad_uncached_other);
    if(++count == 1) {transport_gradient_cr_small_route_report();}
}
#endif

bool transport_gradients_evaluate_gpu_slice(
    struct particle_data *P_host, struct gas_cell_data *CellP_host,
    int num_total, int num_active_full, int64_t csr_total_pairs,
    int n_slice, const int *d_row_map,
    int transport_sub, struct transport_grad_pair_weight *grad_weights, int64_t grad_weight_pairs)
{
    if(n_slice <= 0) {return true;}
#if defined(TSUB_CR_BIN_GRAD_GPU) && !defined(RADTRANSFER) \
    && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED)
    if(transport_sub <= 0 || num_active_full <= 0 || n_slice > num_active_full
       || grad_weights == nullptr || csr_total_pairs > grad_weight_pairs
       || gizmo_gpu_default_space_is_host() != 0
       || !gizmo_particle_storage_device_reads_in_place()
       || !g_substep_dev_csr_active
       || num_active_full > g_substep_dev_csr_rows
       || csr_total_pairs > g_substep_dev_csr_pairs) {
        return false;
    }
    GIZMO_GPU_ENSURE_ALL_FRESH();
    gpu_particles_arena_set_site("density_gpu_transport_grad_slice");
    gpu_particles_arena_acquire(num_total, P_host, CellP_host);
    struct particle_data *P_gpu = gpu_particles_arena_P();
    struct gas_cell_data *CellP_gpu = gpu_particles_arena_CellP();
    if(P_gpu != P_host || CellP_gpu != CellP_host) {return false;}
    struct particle_data *kp = P_gpu;
    struct gas_cell_data *kc = CellP_gpu;
    struct gas_cell_data *kc_write = CellP_gpu;
    const int64_t *pair_starts = g_substep_dev_pair_starts;
    int64_t *offsets = transport_substep_device_offsets();
    int *neighbors = transport_substep_device_neighbors();
    int *active = transport_substep_device_active();
    if(!offsets || !active || (csr_total_pairs > 0 && !neighbors)) {return false;}
#if defined(TRANSPORT_SUBCYCLE) && defined(KOKKOS_ENABLE_CUDA)
    TsubHbmInUseGuard tsub_hbm_guard{&g_tsub_hbm_in_use};
    tsub_hbm_prepare_read_mirror(false, num_total, num_active_full, csr_total_pairs,
                                 All.Transport_Subcycle_N,
                                 true, g_substep_dev_csr_rows, g_substep_dev_csr_pairs,
                                 active, neighbors, P_gpu, CellP_gpu, &kp, &kc);
    if(kp != P_gpu || kc != CellP_gpu) {return false;}
#endif
    const int64_t n_flat = (int64_t)n_slice * N_CR_PARTICLE_BINS;
    try {
        Kokkos::DefaultExecutionSpace exec;
        bool used_g_team = false;
        if constexpr (TSUB_CR_TEAM_SIZE > 1) {
            if(n_flat <= TSUB_CR_TEAM_MAX_LEAGUE) {
                const TransportGradCrBinTeam cr_grad_team{
                    offsets, pair_starts, neighbors, active, kp, kc, kc_write,
                    grad_weights, grad_weight_pairs, d_row_map
                };
                TsubCrBinTeamPolicy g_policy(exec, (int)n_flat, TSUB_CR_TEAM_SIZE);
                g_policy.set_scratch_size(0, Kokkos::PerTeam(TransportGradCrBinTeam::shmem_bytes()));
                Kokkos::parallel_for("transport_grad_cr_bin_slice_kernel", g_policy, cr_grad_team);
                used_g_team = true;
            }
        }
        if(!used_g_team) {
            const TransportGradCrBinRows cr_grad_body{
                offsets, pair_starts, neighbors, active, kp, kc, kc_write,
                grad_weights, grad_weight_pairs, d_row_map
            };
            Kokkos::parallel_for("transport_grad_cr_bin_slice_kernel",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<int64_t>>(
                    exec, 0, n_flat),
                cr_grad_body);
        }
#if !defined(CRFLUID_DIFFUSION_SIMPLE_DEVICE)
        const TransportGradCrDiffFallbackRows diff_body{active, kp, kc, kc_write, d_row_map};
        Kokkos::parallel_for("transport_grad_cr_diff_slice_kernel",
            Kokkos::RangePolicy<>(exec, 0, n_slice), diff_body);
#endif
        (void)tsub_check_launch_error_unfenced("transport_grad_cr_bin_slice_kernel", n_slice);
        transport_substep_async_note_pending();
        return true;
    } catch(...) {
        try { Kokkos::fence("transport_grad_cr_slice_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_gradients_evaluate_gpu_slice: CR gradient recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001,
            "transport_gradients_evaluate_gpu_slice: CR gradient slice kernel failed",
            __FILE__, __LINE__, __FUNCTION__);
        return false;
    }
#else
    (void)P_host; (void)CellP_host; (void)num_total; (void)num_active_full; (void)csr_total_pairs;
    (void)d_row_map; (void)transport_sub; (void)grad_weights; (void)grad_weight_pairs;
    return false;
#endif
}

/* Direct fused Kokkos kernel for transported-fields-only gradient refresh
 * (TRANSPORT_SUBCYCLE_REFRESH_GRADIENTS when neither slope-limiter extrema nor
 * in-loop Eddington-tensor differencing is active). Replaces Mode-A ActiveData /
 * AccumData staging and replays cached 24-byte pair weights on s > 0 for the
 * later-active prefix, writing normalized gradients (and simple CR diffusion
 * coefficients) directly into CellP[i] (which no neighbor read touches). */
bool transport_gradients_evaluate_gpu(
    struct particle_data *P_host, struct gas_cell_data *CellP_host,
    int num_total, int *active_indices_host, int num_active,
    int64_t *csr_offsets_host, int *csr_neighbors_host, int64_t csr_total_pairs,
    int transport_sub, struct transport_grad_pair_weight *grad_weights, int64_t grad_weight_pairs,
    int run_on_host, int update_gas_and_ir_kappas)
{
    (void)update_gas_and_ir_kappas;
    if(num_active <= 0) {return false;}
    const bool exec_on_host = (run_on_host != 0 && gizmo_gpu_default_space_is_host() == 0);
    if(exec_on_host) {transport_subcycle_gpu_finish_setup();}
    struct particle_data *P_gpu = P_host;
    struct gas_cell_data *CellP_gpu = CellP_host;
    if(!exec_on_host) {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        gpu_particles_arena_set_site("density_gpu_transport_grad");
        gpu_particles_arena_acquire(num_total, P_host, CellP_host);
        P_gpu = gpu_particles_arena_P();
        CellP_gpu = gpu_particles_arena_CellP();
    }

    const bool host_zero_copy = (gizmo_gpu_default_space_is_host() != 0) || exec_on_host;
    const int64_t *host_pair_starts = transport_subcycle_pair_starts();
    const int64_t *pair_starts = nullptr;
    const bool use_dev_csr = !host_zero_copy && g_substep_dev_csr_active
                          && num_active <= g_substep_dev_csr_rows && csr_total_pairs <= g_substep_dev_csr_pairs;
    if(!use_dev_csr && csr_total_pairs > 0 && !csr_neighbors_host) {
        if(!gizmo_sym_ensure_host_csr()) {return false;}
        csr_neighbors_host = gizmo_sym_neighbor_list.neighbors;
    }
    if((host_zero_copy || !use_dev_csr) && num_active > 0 && !active_indices_host) {
        if(!transport_subcycle_require_host_rows() || !gizmo_sym_active_indices) {return false;}
        active_indices_host = gizmo_sym_active_indices;
        csr_offsets_host = gizmo_sym_csr_offsets();
        host_pair_starts = transport_subcycle_pair_starts();
    }
    int64_t *d_offsets = nullptr;
    int *d_neighbors = nullptr;
    int *d_active = nullptr;

    if(host_zero_copy) {
        pair_starts = host_pair_starts;
        d_offsets = csr_offsets_host;
        d_neighbors = csr_neighbors_host;
        d_active = active_indices_host;
    } else if(use_dev_csr) {
        pair_starts = g_substep_dev_pair_starts;
        d_offsets = transport_substep_device_offsets();
        d_neighbors = transport_substep_device_neighbors();
        d_active = transport_substep_device_active();
    } else {
        const size_t d_offsets_bytes   = (size_t)(num_active + 1) * sizeof(int64_t);
        const size_t d_neighbors_bytes = (size_t)((csr_total_pairs > 0) ? csr_total_pairs : 1) * sizeof(int);
        const size_t d_active_bytes    = (size_t)num_active * sizeof(int);
        d_offsets   = (int64_t *) gizmo_gpu_alloc_shared(d_offsets_bytes, NULL);
        d_neighbors = (int *)     gizmo_gpu_alloc_shared(d_neighbors_bytes, NULL);
        d_active    = (int *)     gizmo_gpu_alloc_shared(d_active_bytes, NULL);
        if(!d_offsets || !d_neighbors || !d_active) {
            if(d_active)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_active);}
            if(d_neighbors) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_neighbors);}
            if(d_offsets)   {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_offsets);}
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "transport_gradients_evaluate_gpu: could not stage CSR (%.1f MB) for %d active cells",
                     (double)(d_offsets_bytes + d_neighbors_bytes + d_active_bytes) / (1024.0 * 1024.0),
                     num_active);
            gizmo_request_controlled_stop(7715, msg, __FILE__, __LINE__, __FUNCTION__);
            return false;
        }
        memcpy(d_offsets, csr_offsets_host, d_offsets_bytes);
        hydro_copy_csr_neighbors(d_neighbors, csr_neighbors_host, csr_offsets_host,
                                 host_pair_starts, num_active, csr_total_pairs);
        memcpy(d_active, active_indices_host, d_active_bytes);
    }

#ifdef TRANSPORT_GRADIENTS_FUSE_RT_KAPPAS_GPU
    constexpr bool device_opacity = true;
#elif defined(RADTRANSFER)
    // The first compact gather reads the same authoritative particle fields.
    const bool device_opacity = transport_sub == 0 && use_dev_csr
        && gizmo_particle_storage_device_reads_in_place()
        && P_gpu == P_host && CellP_gpu == CellP_host;
#else
    constexpr bool device_opacity = false;
    (void)update_gas_and_ir_kappas;
#endif

    {
        int64_t *offsets = d_offsets;
        int *neighbors = d_neighbors;
        int *active = d_active;
        struct particle_data *kp = P_gpu;
        struct gas_cell_data *kc = CellP_gpu;
        struct gas_cell_data *kc_write = CellP_gpu;
        const int ksub = transport_sub;
        const int k_update_ir_kappas = update_gas_and_ir_kappas;
        (void)k_update_ir_kappas;
        struct transport_grad_pair_weight *kweights = grad_weights;
        const int64_t kweight_pairs = grad_weight_pairs;

#if defined(TRANSPORT_SUBCYCLE) && defined(KOKKOS_ENABLE_CUDA)
        TsubHbmInUseGuard tsub_hbm_guard{&g_tsub_hbm_in_use};
        {
            const int full_act_n = use_dev_csr ? g_substep_dev_csr_rows : num_active;
            const int64_t full_pair_n = use_dev_csr ? g_substep_dev_csr_pairs : csr_total_pairs;
            tsub_hbm_prepare_read_mirror(host_zero_copy, num_total, num_active, csr_total_pairs,
                                         All.Transport_Subcycle_N,
                                         use_dev_csr, full_act_n, full_pair_n,
                                         d_active, d_neighbors,
                                         P_gpu, CellP_gpu, &kp, &kc);
        }
#endif

#ifdef TSUB_CR_BIN_GRAD_GPU
        const bool grad_caller_has_host_postloop =
#if defined(RADTRANSFER) && !defined(TRANSPORT_GRADIENTS_FUSE_RT_KAPPAS_GPU)
            (!device_opacity) ||
#endif
#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED)
            true ||
#endif
            false;
        /* A missing weight cache changes the kernel, not which phase owns the
         * rows. Both device paths can publish on the same ordered stream. */
        const bool can_defer_grad_fence = !grad_caller_has_host_postloop
            && !exec_on_host && !host_zero_copy && use_dev_csr
            && gizmo_particle_storage_device_reads_in_place() && P_gpu == P_host && CellP_gpu == CellP_host
#ifdef KOKKOS_ENABLE_CUDA
            && (kp == P_gpu && kc == CellP_gpu)
#endif
            ;
        auto fail_grad_launch = [](const char *message) {
            try { Kokkos::fence("transport_grad_cr_recover"); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "transport_gradients_evaluate_gpu: CR gradient recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(90009001, message, __FILE__, __LINE__, __FUNCTION__);
        };
#if defined(OTH_P0_SCOREBOARD) && defined(TSUB_CR_GPU_PIPELINE_ELIGIBLE)
        const bool log_small = ThisTask == 0 && num_active < 100000;
#endif
        if(!exec_on_host && !host_zero_copy && kweights != nullptr && csr_total_pairs <= kweight_pairs) {
#if defined(OTH_P0_SCOREBOARD) && defined(TSUB_CR_GPU_PIPELINE_ELIGIBLE)
            if(log_small) {note_cr_small_gradient(true, can_defer_grad_fence);}
#endif
            const int64_t n_flat = (int64_t)num_active * N_CR_PARTICLE_BINS;
            try {
                Kokkos::DefaultExecutionSpace exec;
                if(ksub == 0 && (kweight_pairs > 0 || device_opacity)) {
                    bool used_w_team = false;
                    if constexpr (TSUB_CR_TEAM_SIZE > 1) {
                        if((int64_t)num_active <= TSUB_CR_TEAM_MAX_LEAGUE) {
                            const TransportGradCrWeightsTeam weight_team{
                                offsets, pair_starts, neighbors, active, kp, kc, kc_write,
                                kweights, kweight_pairs, k_update_ir_kappas, device_opacity
                            };
                            TsubCrBinTeamPolicy w_policy(exec, num_active, TSUB_CR_TEAM_SIZE);
                            w_policy.set_scratch_size(0, Kokkos::PerTeam(TransportGradCrWeightsTeam::shmem_bytes()));
                            Kokkos::parallel_for("transport_grad_cr_weights_kernel", w_policy, weight_team);
                            used_w_team = true;
                        }
                    }
                    if(!used_w_team) {
                        const TransportGradCrWeightsRows weight_body{
                            offsets, pair_starts, neighbors, active, kp, kc, kc_write,
                            kweights, kweight_pairs, k_update_ir_kappas, device_opacity
                        };
                        Kokkos::parallel_for("transport_grad_cr_weights_kernel",
                            Kokkos::RangePolicy<>(exec, 0, num_active), weight_body);
                    }
                }
                bool used_g_team = false;
                if constexpr (TSUB_CR_TEAM_SIZE > 1) {
                    if(n_flat <= TSUB_CR_TEAM_MAX_LEAGUE) {
                        const TransportGradCrBinTeam cr_grad_team{
                            offsets, pair_starts, neighbors, active, kp, kc, kc_write,
                            kweights, kweight_pairs
                        };
                        TsubCrBinTeamPolicy g_policy(exec, (int)n_flat, TSUB_CR_TEAM_SIZE);
                        g_policy.set_scratch_size(0, Kokkos::PerTeam(TransportGradCrBinTeam::shmem_bytes()));
                        Kokkos::parallel_for("transport_grad_cr_bin_kernel", g_policy, cr_grad_team);
                        used_g_team = true;
                    }
                }
                if(!used_g_team) {
                    const TransportGradCrBinRows cr_grad_body{
                        offsets, pair_starts, neighbors, active, kp, kc, kc_write,
                        kweights, kweight_pairs
                    };
                    Kokkos::parallel_for("transport_grad_cr_bin_kernel",
                        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<int64_t>>(
                            exec, 0, n_flat),
                        cr_grad_body);
                }
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED) \
    && !defined(CRFLUID_DIFFUSION_SIMPLE_DEVICE)
                const TransportGradCrDiffFallbackRows diff_body{active, kp, kc, kc_write};
                Kokkos::parallel_for("transport_grad_cr_diff_kernel",
                    Kokkos::RangePolicy<>(exec, 0, num_active), diff_body);
#endif
                if(can_defer_grad_fence) {
                    (void)tsub_check_launch_error_unfenced("transport_grad_cr_bin_kernel", num_active);
                    transport_substep_async_note_pending();
                } else {
                    exec.fence("transport_grad_cr_bin_fence");
                    transport_substep_async_note_fenced();
                    gizmo_gpu_check_last_error("transport_grad_cr_bin_kernel", num_active, -1);
                }
            } catch(...) {
                fail_grad_launch("transport_gradients_evaluate_gpu: transport_grad_cr_bin kernel failed");
            }
        } else
#endif
        {
#if defined(OTH_P0_SCOREBOARD) && defined(TSUB_CR_BIN_GRAD_GPU) && defined(TSUB_CR_GPU_PIPELINE_ELIGIBLE)
        if(log_small) {note_cr_small_gradient(false, can_defer_grad_fence);}
#endif
        const bool host_dynamic = (gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long)num_active) != 0);
        auto grad_body = KOKKOS_LAMBDA(int aa) {
            const int i = active[aa];
            const bool enabled = (kp[i].Mass > 0 && kc[i].Density > 0);
            if(!enabled) {
#ifdef COSMIC_RAY_FLUID
                for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {kc_write[i].Gradients.CosmicRayPressure[k] = {};}
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED)
                for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {kc_write[i].CosmicRayDiffusionCoeff[k] = 0;}
#endif
#endif
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
                for(int k = 0; k < N_RT_FREQ_BINS; k++) {kc_write[i].Gradients.Rad_E_gamma_ET[k] = {};}
#endif
#ifdef TRANSPORT_GRADIENTS_FUSE_RT_KAPPAS_GPU
                transport_grad_rt_update_kappas_sync(i, k_update_ir_kappas, kp, kc, kc_write);
#endif
                if(ksub == 0 && kweights != nullptr) {
                    for(int64_t idx = offsets[aa]; idx < offsets[aa + 1]; idx++) {
                        if(idx < kweight_pairs) {kweights[idx].w[0] = kweights[idx].w[1] = kweights[idx].w[2] = 0.0;}
                    }
                }
#if defined(RADTRANSFER) && !defined(TRANSPORT_GRADIENTS_FUSE_RT_KAPPAS_GPU)
                // The opacity pass also visits disabled gradient rows.
                if(device_opacity) {rt_update_kappas_for_cell(i, update_gas_and_ir_kappas, P_gpu, kc_write);}
#endif
                return;
            }

            const Vec3<MyDouble> pos_i = kp[i].Pos;
            const double h_i = kp[i].KernelRadius;
            const double h2_i = h_i * h_i;
            const int sph_gradients_flag_i = SHOULD_I_USE_SPH_GRADIENTS(kc[i].ConditionNumber);
            const int kernel_mode_i = sph_gradients_flag_i ? 0 : -1;
            double hinv = 0, hinv3 = 0, hinv4 = 0;
            const int64_t row_beg = offsets[aa], row_end = offsets[aa + 1];
            const int64_t pair_shift = pair_starts ? pair_starts[aa] - row_beg : 0;
            const bool need_geom = (ksub == 0) || (kweights == nullptr) || (row_end > kweight_pairs);
            if(need_geom && h_i > 0) {kernel_hinv(h_i, &hinv, &hinv3, &hinv4);}

#ifdef COSMIC_RAY_FLUID
            double local_pCR[N_CR_PARTICLE_BINS];
            double g_cr[N_CR_PARTICLE_BINS][3];
            const double cr_inv_vol_i = (kc[i].Mass > 0 && kc[i].Density > 0) ? (kc[i].Density / kc[i].Mass) : 0.0;
            for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
                double ecr_i = kc[i].CosmicRayEnergyPred[k];
                local_pCR[k] = (ecr_i > 0) ? ((GAMMA_COSMICRAY(k) - 1.) * ecr_i * cr_inv_vol_i) : 0.0;
                g_cr[k][0] = g_cr[k][1] = g_cr[k][2] = 0.0;
            }
#endif
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
            const double V_i = (MyFloat)kp[i].Mass / (MyDouble)kc[i].Density;
            const double V_i_inv = 1.0 / V_i;
            double local_rad_n[N_RT_FREQ_BINS];
            double g_rt[N_RT_FREQ_BINS][3];
            for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                local_rad_n[k] = kc[i].Rad_E_gamma_Pred[k] * V_i_inv;
                g_rt[k][0] = g_rt[k][1] = g_rt[k][2] = 0.0;
            }
#endif

            for(int64_t idx = row_beg; idx < row_end; idx++) {
                const int j = neighbors[idx + pair_shift];
                double wx = 0.0, wy = 0.0, wz = 0.0;
                if(ksub > 0 && kweights != nullptr && idx < kweight_pairs) {
                    wx = kweights[idx].w[0];
                    wy = kweights[idx].w[1];
                    wz = kweights[idx].w[2];
                    if(wx == 0.0 && wy == 0.0 && wz == 0.0) {continue;}
                } else {
                    const bool store_w = (ksub == 0 && kweights != nullptr && idx < kweight_pairs);
                    if(store_w) {kweights[idx].w[0] = kweights[idx].w[1] = kweights[idx].w[2] = 0.0;}
#ifdef HYDRO_MULTIFLUID
                    if(!same_lagrangian_fluid_id(kp[i].FluidType, kp[j].FluidType)) {continue;}
#endif
                    struct kernel_GasGrad kernel;
                    kernel.h_i = h_i;
                    double r2 = 0, h_j = 0;
                    if(!gradient_pair_separation(pos_i, &kernel, j, kp, kc, &r2, &h_j)) {continue;}
                    if(r2 >= h2_i) {continue;}
                    kernel.r = sqrt(r2);
                    double u = kernel.r * hinv;
                    kernel_main(u, hinv3, hinv4, &kernel.wk_i, &kernel.dwk_i, kernel_mode_i);
                    const double wk = gradient_pair_weight(&kernel, sph_gradients_flag_i, kp[j].Mass);
                    wx = -wk * kernel.dp[0];
                    wy = -wk * kernel.dp[1];
                    wz = -wk * kernel.dp[2];
                    if(store_w) {
                        kweights[idx].w[0] = wx;
                        kweights[idx].w[1] = wy;
                        kweights[idx].w[2] = wz;
                    }
                    if(wx == 0.0 && wy == 0.0 && wz == 0.0) {continue;}
                }

#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
                const double V_j_inv = kc[j].Density / kp[j].Mass;
#endif
#ifdef COSMIC_RAY_FLUID
                {
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
                    const double cr_inv_vol_j = (kc[j].Mass > 0 && kc[j].Density > 0)
                                                ? ((kc[j].Mass == kp[j].Mass) ? V_j_inv : (kc[j].Density / kc[j].Mass))
                                                : 0.0;
#else
                    const double cr_inv_vol_j = (kc[j].Mass > 0 && kc[j].Density > 0) ? (kc[j].Density / kc[j].Mass) : 0.0;
#endif
                    for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
                        const double ecr_j = kc[j].CosmicRayEnergyPred[k];
                        const double pcr_j = (ecr_j > 0) ? ((GAMMA_COSMICRAY(k) - 1.) * ecr_j * cr_inv_vol_j) : 0.0;
                        const double d = pcr_j - local_pCR[k];
                        g_cr[k][0] += wx * d;
                        g_cr[k][1] += wy * d;
                        g_cr[k][2] += wz * d;
                    }
                }
#endif
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
                {
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                        const double d = kc[j].Rad_E_gamma_Pred[k] * V_j_inv - local_rad_n[k];
                        g_rt[k][0] += wx * d;
                        g_rt[k][1] += wy * d;
                        g_rt[k][2] += wz * d;
                    }
                }
#endif
            }

            /* Fused NV_T / SPH gradient normalization + ET projection + simple CR diffusivity */
            const double sph_fac = (sph_gradients_flag_i && kc[i].Density > 0) ? ((double)kp[i].DrkernNgbFactor / (double)kc[i].Density) : 1.0;
#ifdef COSMIC_RAY_FLUID
            for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
                Vec3<MyDouble> gv = {{g_cr[k][0], g_cr[k][1], g_cr[k][2]}};
                if(sph_gradients_flag_i) {gv *= sph_fac;} else {gv = kc[i].NV_T.matvec(gv);}
                kc_write[i].Gradients.CosmicRayPressure[k] = gv;
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED)
                if(kc != kc_write) {kc[i].Gradients.CosmicRayPressure[k] = gv;}
#endif
            }
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED)
            CalculateAndAssign_CosmicRay_DiffusionAndStreamingCoefficients(i, kp, kc);
            if(kc != kc_write) {
                for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {kc_write[i].CosmicRayDiffusionCoeff[k] = kc[i].CosmicRayDiffusionCoeff[k];}
            }
#endif
#endif
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
            for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                Vec3<MyDouble> gv = {{(MyDouble)(MyFloat)g_rt[k][0], (MyDouble)(MyFloat)g_rt[k][1], (MyDouble)(MyFloat)g_rt[k][2]}};
                if(sph_gradients_flag_i) {gv *= sph_fac;} else {gv = kc[i].NV_T.matvec(gv);}
                kc_write[i].Gradients.Rad_E_gamma_ET[k] = kc[i].ET[k].matvec(gv);
            }
#endif
#ifdef TRANSPORT_GRADIENTS_FUSE_RT_KAPPAS_GPU
            transport_grad_rt_update_kappas_sync(i, k_update_ir_kappas, kp, kc, kc_write);
#endif
            (void)sph_fac;
#if defined(RADTRANSFER) && !defined(TRANSPORT_GRADIENTS_FUSE_RT_KAPPAS_GPU)
            if(device_opacity) {rt_update_kappas_for_cell(i, update_gas_and_ir_kappas, P_gpu, kc_write);}
#endif
        };
        if(exec_on_host) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if(host_dynamic)
#endif
            for(int aa = 0; aa < num_active; aa++) {grad_body(aa);}
#ifdef TSUB_CR_BIN_GRAD_GPU
        } else if(can_defer_grad_fence) {
            try {
                const Kokkos::DefaultExecutionSpace exec;
#ifdef KOKKOS_ENABLE_HIP
                Kokkos::parallel_for("transport_grad_direct_kernel", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 1>>(exec, 0, num_active), grad_body);
#else
                Kokkos::parallel_for("transport_grad_direct_kernel", Kokkos::RangePolicy<>(exec, 0, num_active), grad_body);
#endif
                (void)tsub_check_launch_error_unfenced("transport_grad_direct_kernel", num_active);
                transport_substep_async_note_pending();
            } catch(...) {
                fail_grad_launch("transport_gradients_evaluate_gpu: transport_grad_direct_kernel failed");
            }
#endif
        } else {
            gizmo_gpu_kernel_launch_host_dynamic("transport_grad_direct_kernel", num_active, host_dynamic, grad_body);
        }
        }
    }

    if(!host_zero_copy && !use_dev_csr) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_active);
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_neighbors);
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_offsets);
    }
    if(!exec_on_host) {gpu_particles_arena_invalidate();}
    return device_opacity;
}
#else
bool transport_gradients_evaluate_gpu_slice(
    struct particle_data *P_host, struct gas_cell_data *CellP_host,
    int num_total, int num_active_full, int64_t csr_total_pairs,
    int n_slice, const int *d_row_map,
    int transport_sub, struct transport_grad_pair_weight *grad_weights, int64_t grad_weight_pairs)
{
    (void)P_host; (void)CellP_host; (void)num_total; (void)num_active_full; (void)csr_total_pairs;
    (void)n_slice; (void)d_row_map; (void)transport_sub; (void)grad_weights; (void)grad_weight_pairs;
    return false;
}
#endif /* TRANSPORT_GRADIENTS_DIRECT_FASTPATH */
#if defined(TSUB_CR_GPU_PIPELINE_ELIGIBLE) && defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && !defined(TSUB_CR_BIN_GRAD_GPU)
static_assert(false, "TSUB_CR_GPU_PIPELINE_ELIGIBLE with TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS requires TSUB_CR_BIN_GRAD_GPU");
#endif

#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
int cr_shock_prefilter_candidates_gpu(const int *active, int n_active,
                                      double compression_floor,
                                      std::vector<int> &cand_rows_out)
{
    cand_rows_out.clear();
    if(gizmo_particle_storage_is_device_resident() == 0
       || gizmo_gpu_default_space_is_host()
       || n_active <= 0 || !active
       || g_gx_qbuild_pool.closed || g_gx_qbuild_pool.in_use
       || !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long) n_active)) {
        return 0;
    }
    struct InUseGuard {
        int &f;
        explicit InUseGuard(int &x) : f(x) {f = 1;}
        ~InUseGuard() {f = 0;}
    } guard(g_gx_qbuild_pool.in_use);

    const size_t need = (size_t) n_active;
    if(g_gx_qbuild_pool.act_cap < need) {
        if(!gizmo_device_has_room(need * sizeof(int), 0.75)) {return 0;}
        int *nb = (int *) gizmo_gpu_alloc_device(need * sizeof(int), "cr_shock_act");
        if(!nb) {return 0;}
        if(g_gx_qbuild_pool.d_act) {gizmo_gpu_free_device(g_gx_qbuild_pool.d_act);}
        g_gx_qbuild_pool.d_act = nb;
        g_gx_qbuild_pool.act_cap = need;
    }
    if(g_gx_qbuild_pool.pos_cap < need) {
        if(!gizmo_device_has_room(need * sizeof(int), 0.75)) {return 0;}
        int *nb = (int *) gizmo_gpu_alloc_device(need * sizeof(int), "cr_shock_pos");
        if(!nb) {return 0;}
        if(g_gx_qbuild_pool.d_pos) {gizmo_gpu_free_device(g_gx_qbuild_pool.d_pos);}
        g_gx_qbuild_pool.d_pos = nb;
        g_gx_qbuild_pool.pos_cap = need;
    }

    const Kokkos::DefaultExecutionSpace ex;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        using UmDevInt  = Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        using UmHostCInt = Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        using UmHostInt  = Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

        int *d_act = g_gx_qbuild_pool.d_act;
        int *d_pos = g_gx_qbuild_pool.d_pos;
        Kokkos::deep_copy(ex, UmDevInt(d_act, need), UmHostCInt(active, need));

        const struct particle_data *kp = P;
        const struct gas_cell_data *kc = CellP;
        const double cf_a2inv = All.cf_a2inv;
        const double cf_atime = All.cf_atime;
        const double cf_hubble_a = All.cf_hubble_a;
        const int comoving = All.ComovingIntegrationOn;
        int n_cand = 0;
        Kokkos::parallel_scan("cr_shock_prefilter", Kokkos::RangePolicy<>(ex, 0, n_active),
            KOKKOS_LAMBDA(const int row, int &update, const bool final_pass) {
                const int i = d_act[row];
                int pass = 0;
                const struct particle_data &particle = kp[i];
                const struct gas_cell_data &cell = kc[i];
                if(cr_shock_gas_state(particle, cell)) {
                    const Vec3<double> grad_p = cell.Gradients.Pressure;
                    const double grad_p2 = grad_p.norm_sq();
                    const Vec3<double> grad_rho = cell.Gradients.Density;
                    double div_v = cell.Gradients.Velocity.trace() * cf_a2inv;
                    if(comoving) {div_v += NUMDIMS * cf_hubble_a;}
                    const double cs = cell.effective_soundspeed();
                    const double h_phys = particle.KernelRadius * cf_atime;
                    if((grad_p2 > 0.) && isfinite(grad_p2) && (cs > 0.) && (h_phys > 0.) && (div_v < 0.)) {
                        const double aligned_gradient = dot(grad_p, grad_rho);
                        if((aligned_gradient > 0.) && isfinite(aligned_gradient)) {
                            const double comp_est = (-div_v) * h_phys / cs;
                            if((comp_est >= compression_floor) && isfinite(comp_est)) {
                                pass = 1;
                            }
                        }
                    }
                }
                if(final_pass && pass) {d_pos[update] = row;}
                update += pass;
            }, n_cand);
        if(gizmo_gpu_check_last_error("cr_shock_prefilter", n_active, 0) != 0) {return 0;}
        if(n_cand > 0) {
            cand_rows_out.resize((size_t) n_cand);
            Kokkos::deep_copy(ex, UmHostInt(cand_rows_out.data(), (size_t) n_cand),
                              UmDevInt(d_pos, (size_t) n_cand));
            ex.fence("cr_shock_prefilter_d2h");
        }
        return 1;
    } catch(...) {
        try { ex.fence("cr_shock_prefilter_err"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "cr_shock_prefilter_candidates_gpu: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        cand_rows_out.clear();
        return 0;
    }
}

int cr_shock_clear_expired_gpu(const int *active, int n_active)
{
    if(gizmo_particle_storage_is_device_resident() == 0
       || gizmo_gpu_default_space_is_host()
       || n_active <= 0 || !active
       || g_gx_qbuild_pool.closed || g_gx_qbuild_pool.in_use
       || !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long) n_active)) {
        return 0;
    }
    struct InUseGuard {
        int &f;
        explicit InUseGuard(int &x) : f(x) {f = 1;}
        ~InUseGuard() {f = 0;}
    } guard(g_gx_qbuild_pool.in_use);

    const size_t need = (size_t) n_active;
    if(g_gx_qbuild_pool.act_cap < need) {
        if(!gizmo_device_has_room(need * sizeof(int), 0.75)) {return 0;}
        int *nb = (int *) gizmo_gpu_alloc_device(need * sizeof(int), "cr_shock_act");
        if(!nb) {return 0;}
        if(g_gx_qbuild_pool.d_act) {gizmo_gpu_free_device(g_gx_qbuild_pool.d_act);}
        g_gx_qbuild_pool.d_act = nb;
        g_gx_qbuild_pool.act_cap = need;
    }
    const Kokkos::DefaultExecutionSpace ex;
    try {
        using UmDevInt   = Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        using UmHostCInt = Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        int *d_act = g_gx_qbuild_pool.d_act;
        Kokkos::deep_copy(ex, UmDevInt(d_act, need), UmHostCInt(active, need));
        struct gas_cell_data *kc = CellP;
        const integertime ti_now = All.Ti_Current;
        Kokkos::parallel_for("cr_shock_clear_expired", Kokkos::RangePolicy<>(ex, 0, n_active),
            KOKKOS_LAMBDA(const int row) {
                auto &crossing = kc[d_act[row]].CRShock;
                if(crossing.expiry > 0 && ti_now >= crossing.expiry) {crossing.clear_balance();}
            });
        ex.fence("cr_shock_clear_expired");
        if(gizmo_gpu_check_last_error("cr_shock_clear_expired", n_active, 0) != 0) {return 0;}
        return 1;
    } catch(...) {
        try { ex.fence("cr_shock_clear_expired_err"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "cr_shock_clear_expired_gpu: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
}
#endif

