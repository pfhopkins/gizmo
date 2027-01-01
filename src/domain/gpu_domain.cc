/* gpu_domain.cc
 *
 * Device data plane of the domain decomposition: the passes over P[]/CellP[] that domain.cc would
 * otherwise make from the host across the CPU-GPU fabric, run where the particle records live.
 *
 *   - Peano keys of every particle, the local extent and the extent-validity test;
 *   - the per-particle costing record (domain_cost_functions.h), gathered once per decomposition so
 *     every costing / histogram loop on the host reads 32 host-local bytes per particle;
 *   - the export flags (Type |= 32 / |= 16) and the per-destination counts;
 *   - the export pack (bucketed by destination, gas first, ascending slot within a bucket -- the
 *     host packing order exactly), the compaction moves and the non-gas shift of domain_exchange.
 *
 * Bit parity: every result is either an integer, a copy, a min/max, or a per-particle value with
 * no order-dependent rounding.  The order-dependent float sums of the decomposition stay on the host
 * (over the gathered records), in the exact order they always ran in.
 *
 * Every entry point returns 1 when the device did the work and 0 when it declined -- host backend,
 * coherent host/device memory (the host reads the records at full speed there), particle storage
 * the device cannot read in place, fewer particles than the offload threshold, or no device memory.
 * A decline leaves P[]/CellP[] untouched; the caller then runs its host loop.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <limits.h>
#include <float.h>
#include <math.h>
#include <type_traits>
#include <vector>

#include <Kokkos_Core.hpp>
#include <Kokkos_BitManipulation.hpp>
#include <Kokkos_Sort.hpp>
#if defined(KOKKOS_ENABLE_HIP)
#include <rocprim/device/device_radix_sort.hpp>
#elif defined(KOKKOS_ENABLE_CUDA)
#include <cub/device/device_radix_sort.cuh>
#endif

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/gpu_error_check.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "../system/gpu_particles_arena.h"
#include "../system/peano_coincident.h"
#include "../core/wakeup_sidecar.h"
#include "../core/timestep_functions.h"
#if defined(GALSF) && !defined(CHIMES) && defined(GIZMO_TIMESTEP_STELLAR_AGE_DEVICE)
#include "../gravity/cosmology_functions.h"
#include "../galaxy_sf/stellar_evolution_functions.h"
#endif
#include "../gravity/gpu_peano_walk_functions.h"   /* gpu_peano_and_morton_key: the device copy of the key the host forms */
#include "domain_key_functions.h"
#include "oth_b0_census.h"
#include "domain_cost_functions.h"
#include "gpu_domain_sort.h"
#include "gpu_domain.h"

#if defined(__clang__)
#pragma clang fp contract(off)   /* nothing here may fuse a multiply into an add the host keeps separate */
#endif

namespace {

using DdExec  = Kokkos::DefaultExecutionSpace;
using DdDev   = GIZMO_KOKKOS_DEVICE_SPACE;
using DdIdx64 = Kokkos::RangePolicy<DdExec, Kokkos::IndexType<int64_t>>;

/* Persistent grow-only device scratch retained across decompositions up to a bounded
 * 256 MiB cap (trimmed under device pressure via gpu_domain_trim_if_idle() when idle,
 * and fully freed at shutdown via gpu_domain_release()). */
static constexpr size_t GPU_DOMAIN_SCRATCH_RETAIN_CAP = 256ULL * 1024ULL * 1024ULL;
struct DdBuf {void *p = nullptr; size_t cap = 0;};
static DdBuf g_bulk;    /* records / export order */
static DdBuf g_keys;    /* cached Peano keys from gpu_domain_peano_keys (reused by gpu_domain_walk_topleaves) */
static DdBuf g_dest;    /* destination task of every particle */
static DdBuf g_small;   /* per-destination counts, move lists */
static DdBuf g_pack;    /* staged export records (non-direct sends) */
static DdBuf g_xkeys;   /* direct exchange: send keys (export order), then received keys */
static DdBuf g_xdesc;   /* direct exchange: per-round send/recv slice tables and word prefixes */
static DdBuf g_hist;    /* device leaf histograms (GPU sumCost) */
static DdBuf g_seg_bounds; /* cached device copy of DomainStartList/DomainEndList (shadow-verified) */
static std::vector<int> g_seg_bounds_shadow;
static bool g_hist_fence_pending = false;
struct GpuDomainHistState {
    bool valid = false;
    int n = 0;
    int ntl = 0;
    int nsub = 0;
    int nsub_tot = 0;
    int ncool = 0;
    int ngrav = 0;
    int ntb = 0;
    int prepay = 0;
    int grnr = -1;
    uint64_t active_timebin_mask = 0ULL;
    double inv_grav_total = 0.0;
    double inv_hydro_total = 0.0;
    double stellar_prior_scale = 0.0;
    double subcycle_norm_factor = 0.0;
    int subcycle_ref_bin = -1;
    int add_subcycle_to_work = 0;
    double cooling_norm_factor = 0.0;
    int cooling_ref_bin = -1;
    int add_cooling_to_work = 0;
    signed char sub_map[TIMEBINS] = {};
    signed char sub_hi_map[TIMEBINS] = {};
    signed char cool_map[TIMEBINS] = {};
    signed char grav_map[TIMEBINS] = {};
    signed char last_k[TIMEBINS] = {};
    size_t n_dbl_slots = 0;
    size_t flt_off = 0;
    size_t cnt_off = 0;
};
static GpuDomainHistState g_hist_state;
static int   g_dest_n = -1;   /* particles g_dest describes; -1 when it describes none */
static int   g_keys_n = -1, g_walk_n = -1;
/* g_bulk holds the sorted export order of g_order_m particles out of g_order_n (else -1). */
static int   g_order_n = -1, g_order_m = -1;

/* Persistent across lightweight repartitions; invalidated on full TopNodes rebuild and freed at shutdown. */
struct GpuTopNodeWalk { int Daughter; int Leaf; };
static DdBuf g_topwalk;
static int   g_topwalk_valid = 0;
static int   g_topwalk_ntop  = 0;
static bool g_domain_scratch_idle = false;

static void dd_buf_free(DdBuf &b) {if(b.p) {gizmo_gpu_free_device(b.p);} b.p = nullptr; b.cap = 0;}

static void dd_buf_free_unfenced(DdBuf &b)
{
    if(b.p) {gizmo_gpu_free_device_unfenced(b.p);}
    b.p = nullptr;
    b.cap = 0;
}

static size_t dd_cache_rounded_bytes(size_t n)
{
    if(n == 0) {return 0;}
    if(n > (256ULL << 20)) {return n;}
    size_t p = 1;
    while(p < n) {p <<= 1;}
    return p;
}

static void *dd_buf_reserve(DdBuf &b, size_t bytes, const char *label)
{
    g_domain_scratch_idle = false;
    if(bytes == 0) {bytes = 8;}
    if(&b == &g_bulk) {g_order_n = g_order_m = g_walk_n = -1;}
    if(&b == &g_hist) {g_hist_state.valid = false;}
    if(b.p && b.cap >= bytes) {return b.p;}
    dd_buf_free(b);
    if(!gizmo_device_has_room(bytes, 0.5)) {return nullptr;}
    b.p = gizmo_gpu_alloc_device(bytes, label);
    b.cap = b.p ? bytes : 0;
    return b.p;
}

/* A failed launch or fence: drain what is in flight; a device that cannot even fence is not to be trusted further. */
static void dd_recover(void)
{
    g_hist_state.valid = false;
    try {Kokkos::fence("gpu_domain_recover");}
    catch(...) {gizmo_fatal_hard_exit_reviewed(90032001, "gpu_domain: recovery fence failed", __FILE__, __LINE__, __FUNCTION__);}
}

template <class Policy, class F>
static bool dd_for_async(const char *tag, const Policy &policy, const F &f)
{
    try {Kokkos::parallel_for(tag, policy, f);}
    catch(...) {dd_recover(); return false;}
    return true;
}

static char  *g_pin_small_d2h     = nullptr;
static size_t g_pin_small_d2h_cap = 0;
static constexpr size_t g_pin_small_d2h_max = (size_t)4 * 1024 * 1024;

static char *dd_pin_small_reserve(size_t bytes)
{
    if(bytes == 0) {bytes = 8;}
    if(bytes > g_pin_small_d2h_max) {return nullptr;}
    if(g_pin_small_d2h && g_pin_small_d2h_cap >= bytes) {return g_pin_small_d2h;}
    if(g_pin_small_d2h) {gizmo_gpu_free_pinned_host(g_pin_small_d2h); g_pin_small_d2h = nullptr; g_pin_small_d2h_cap = 0;}
    const size_t cap = std::min(g_pin_small_d2h_max, std::max(bytes, (size_t)4096));
    g_pin_small_d2h = static_cast<char *>(gizmo_gpu_alloc_pinned_host(cap, "gpu_domain_small_d2h_pin"));
    g_pin_small_d2h_cap = g_pin_small_d2h ? cap : 0;
    return g_pin_small_d2h;
}

static bool dd_fence(const char *tag, long long n)
{
    try {DdExec{}.fence(tag);}
    catch(...) {dd_recover(); return false;}
    return gizmo_gpu_check_last_error(tag, (int) (n < INT_MAX ? n : INT_MAX)) == 0;
}

template <class Policy, class F>
static bool dd_for(const char *tag, const Policy &policy, const F &f, long long n)
{
    return dd_for_async(tag, policy, f) && dd_fence(tag, n);
}

template <class F, class R>
static bool dd_reduce(const char *tag, int n, const F &f, const R &reducer)
{
    try {Kokkos::parallel_reduce(tag, Kokkos::RangePolicy<DdExec>(0, n), f, reducer);}
    catch(...) {dd_recover(); return false;}
    return gizmo_gpu_check_last_error(tag, n) == 0;
}

/* Record copies as whole machine words, one word per lane, so a warp moves consecutive words.  The
 * word is the widest the record's size and alignment allow. */
template <class Rec> struct DdWord {
    using type = typename std::conditional<(sizeof(Rec) % 8 == 0 && alignof(Rec) >= 8), uint64_t,
                 typename std::conditional<(sizeof(Rec) % 4 == 0 && alignof(Rec) >= 4), uint32_t, unsigned char>::type>::type;
    static constexpr int64_t count = (int64_t) (sizeof(Rec) / sizeof(type));
};

/* Gather a word at a time using the selected slot in each order entry. */
template <int SlotShift = 0, class Rec, class Ord>
static bool dd_gather_records_async(const char *tag, Rec *dst, const Rec *src, int64_t n, const Ord *ord)
{
    using W = typename DdWord<Rec>::type;
    constexpr int64_t NW = DdWord<Rec>::count;
    unsigned char *d = (unsigned char *) dst;
    const unsigned char *s = (const unsigned char *) src;
    return dd_for_async(tag, DdIdx64(0, n * NW), KOKKOS_LAMBDA(const int64_t t) {
        const int64_t j = t / NW, w = t - j * NW;
        const int64_t k = ord ? (int64_t) ((ord[j] >> SlotShift) & 0xFFFFFFFFull) : j;
        W tmp;
        memcpy(&tmp, s + (k * NW + w) * (int64_t) sizeof(W), sizeof(W));
        memcpy(d + (j * NW + w) * (int64_t) sizeof(W), &tmp, sizeof(W));
    });
}

template <class Rec>
static bool dd_gather_records(const char *tag, Rec *dst, const Rec *src, int64_t n, const unsigned long long *ord)
{
    constexpr int64_t NW = DdWord<Rec>::count;
    return dd_gather_records_async(tag, dst, src, n, ord) && dd_fence(tag, n * NW);
}

/* P[dst(j)] = P[src(j)] (and CellP), word by word; dst and src slots must be disjoint. */
template <class Rec>
static bool dd_move_records_async(const char *tag, Rec *base, const int *dst, const int *src, int64_t n)
{
    using W = typename DdWord<Rec>::type;
    constexpr int64_t NW = DdWord<Rec>::count;
    unsigned char *b = (unsigned char *) base;
    return dd_for_async(tag, DdIdx64(0, n * NW), KOKKOS_LAMBDA(const int64_t t) {
        const int64_t j = t / NW, w = t - j * NW;
        W tmp;
        memcpy(&tmp, b + ((int64_t) src[j] * NW + w) * (int64_t) sizeof(W), sizeof(W));
        memcpy(b + ((int64_t) dst[j] * NW + w) * (int64_t) sizeof(W), &tmp, sizeof(W));
    });
}

template <class Rec>
static bool dd_move_records(const char *tag, Rec *base, const int *dst, const int *src, int64_t n)
{
    constexpr int64_t NW = DdWord<Rec>::count;
    return dd_move_records_async(tag, base, dst, src, n) && dd_fence(tag, n * NW);
}

/* Swap P[a(j)] <-> P[b(j)] (and CellP), word by word; a and b slots must be disjoint. */
template <class Rec>
static bool dd_swap_records_async(const char *tag, Rec *base, const int *a, const int *b, int64_t n)
{
    using W = typename DdWord<Rec>::type;
    constexpr int64_t NW = DdWord<Rec>::count;
    unsigned char *ptr = (unsigned char *) base;
    return dd_for_async(tag, DdIdx64(0, n * NW), KOKKOS_LAMBDA(const int64_t t) {
        const int64_t j = t / NW, w = t - j * NW;
        const int64_t oa = ((int64_t) a[j] * NW + w) * (int64_t) sizeof(W);
        const int64_t ob = ((int64_t) b[j] * NW + w) * (int64_t) sizeof(W);
        W ta, tb;
        memcpy(&ta, ptr + oa, sizeof(W));
        memcpy(&tb, ptr + ob, sizeof(W));
        memcpy(ptr + oa, &tb, sizeof(W));
        memcpy(ptr + ob, &ta, sizeof(W));
    });
}

struct ClosestEligibleGas {
    struct value_type {
        double r2;
        int index;
        double runner_up_r2;
    };

    const particle_data *particles;
    const gas_cell_data *cells;
    double px, py, pz;

    KOKKOS_INLINE_FUNCTION void init(value_type &best) const {best = {DBL_MAX, -1, DBL_MAX};}
    KOKKOS_INLINE_FUNCTION void join(value_type &best, const value_type &candidate) const
    {
        if(candidate.r2 < best.r2 || (candidate.r2 == best.r2 && candidate.index < best.index)) {
            const double previous = best.r2;
            best = candidate;
            if(previous < best.runner_up_r2) {best.runner_up_r2 = previous;}
        } else if(candidate.r2 < best.runner_up_r2) {
            best.runner_up_r2 = candidate.r2;
        }
    }

    KOKKOS_INLINE_FUNCTION void operator()(int j, value_type &best) const
    {
        const auto &p = particles[j];
        const auto &cell = cells[j];
        if(p.Type == 0 && p.Mass > 0 && cell.Density > 0 && cell.recent_refinement_flag == 0) {
            const double dx = p.Pos[0] - px, dy = p.Pos[1] - py, dz = p.Pos[2] - pz;
#if defined(__CUDA_ARCH__)
            const double r2 = __dadd_rn(__dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy)), __dmul_rn(dz, dz));
#else
            const double r2 = dx * dx + dy * dy + dz * dz;
#endif
            join(best, {r2, j, DBL_MAX});
        }
    }
};

/* Single-pass scan for dead particles (Mass <= 0 || !isfinite(Mass)):
 * v[0] = smallest dead index (init n), v[1] = dead count in [0, ngas), v[2] = dead count in [ngas, n). */
struct DdDeadScan
{
    using value_type = int64_t[];
    const unsigned value_count = 3;
    const struct particle_data *pp;
    int n;
    int ngas;
    KOKKOS_INLINE_FUNCTION void operator()(const int k, value_type v) const
    {
        const double m = (double) pp[k].Mass;
        if(m <= 0.0 || !isfinite(m)) {
            if((int64_t) k < v[0]) {v[0] = (int64_t) k;}
            if(k < ngas) {v[1] += 1;} else {v[2] += 1;}
        }
    }
    KOKKOS_INLINE_FUNCTION void join(value_type dst, const value_type src) const
    {
        if(src[0] < dst[0]) {dst[0] = src[0];}
        dst[1] += src[1];
        dst[2] += src[2];
    }
    KOKKOS_INLINE_FUNCTION void init(value_type v) const {v[0] = (int64_t) n; v[1] = 0; v[2] = 0;}
};

/* Local extent as six minima: (x, y, z) and (-x, -y, -z).  Each starts where the host's does (MAX_REAL_NUMBER, and
 * -MAX_REAL_NUMBER for the maxima) and takes the same strict comparison, so a NaN coordinate is ignored as there. */
struct DdExtent
{
    using value_type = double[];
    const unsigned value_count = 6;
    const struct particle_data *pp;
    int grnr;
    KOKKOS_INLINE_FUNCTION void operator()(const int i, value_type v) const
    {
#ifdef SUBFIND
        if(grnr >= 0 && pp[i].GrNr != grnr) {return;}
#endif
        for(int k = 0; k < 3; k++) {
            const double x = pp[i].Pos[k];
            if(x < v[k]) {v[k] = x;}
            if(-x < v[3 + k]) {v[3 + k] = -x;}
        }
    }
    KOKKOS_INLINE_FUNCTION void join(value_type dst, const value_type src) const
    {
        for(int k = 0; k < 6; k++) {if(src[k] < dst[k]) {dst[k] = src[k];}}
    }
    KOKKOS_INLINE_FUNCTION void init(value_type v) const {for(int k = 0; k < 6; k++) {v[k] = MAX_REAL_NUMBER;}}
};

} // namespace


int gpu_domain_device_storage_active(void)
{
    return gizmo_particle_storage_is_device_resident() ? 1 : 0;
}


int gpu_domain_takes(long long n)
{
    if(!gpu_domain_device_storage_active()) {return 0;}
    if(n <= 0 || n > (long long) INT_MAX) {return 0;}
    return gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, n) ? 1 : 0;
}


int gpu_domain_build_keys(int n)
{
    g_keys_n = g_walk_n = -1;
    if(!gpu_domain_takes(n)) {return 0;}
    peanokey *keys = (peanokey *) dd_buf_reserve(g_keys, (size_t) n * sizeof(peanokey), "gpu_domain_keys");
    if(!keys) {return 0;}
    const struct particle_data *pp = P;
    const double c0 = DomainCorner[0], c1 = DomainCorner[1], c2 = DomainCorner[2], len = DomainLen;
    if(!dd_for("gpu_domain_peano_keys", Kokkos::RangePolicy<DdExec>(0, n), KOKKOS_LAMBDA(const int i) {
        uint64_t c[3];
        domain_key_integer_coordinates(pp[i].Pos[0], pp[i].Pos[1], pp[i].Pos[2], c0, c1, c2, len, BITS_PER_DIMENSION, c);
        Morton128 m;
        keys[i] = gpu_peano_and_morton_key(c[0], c[1], c[2], BITS_PER_DIMENSION, &m);
    }, n)) {return 0;}
    g_keys_n = n;
    return 1;
}

void gpu_domain_invalidate_keys(void)
{
    g_keys_n = g_walk_n = -1;
}

int gpu_domain_build_keys_and_check_extent(int n, int *outgrown_out)
{
    g_keys_n = g_walk_n = -1;
    if(!outgrown_out || !gpu_domain_takes(n)) {return 0;}
    peanokey *keys = (peanokey *) dd_buf_reserve(g_keys, (size_t) n * sizeof(peanokey), "gpu_domain_keys");
    if(!keys) {return 0;}
    const struct particle_data *pp = P;
    const double c0 = DomainCorner[0], c1 = DomainCorner[1], c2 = DomainCorner[2], len = DomainLen;
    int any = 0;
    if(!dd_reduce("gpu_domain_keys_and_extent", n, KOKKOS_LAMBDA(const int i, int &acc) {
        const double x = pp[i].Pos[0], y = pp[i].Pos[1], z = pp[i].Pos[2];
        if(position_outside_domain_extent(x, y, z, c0, c1, c2, len)) {
            acc |= 1;
            return;
        }
        uint64_t c[3];
        domain_key_integer_coordinates(x, y, z, c0, c1, c2, len, BITS_PER_DIMENSION, c);
        Morton128 m;
        keys[i] = gpu_peano_and_morton_key(c[0], c[1], c[2], BITS_PER_DIMENSION, &m);
    }, Kokkos::BOr<int>(any))) {return 0;}
    *outgrown_out = any;
    g_keys_n = any ? -1 : n;
    return 1;
}

int gpu_domain_copy_keys(peanokey *key_out, int n)
{
    return key_out && n > 0 && g_keys_n == n &&
           gizmo_gpu_copy_from_device_staged(key_out, g_keys.p, (size_t) n * sizeof(peanokey));
}

int gpu_domain_peano_keys(peanokey *key_out, int n)
{
    return gpu_domain_build_keys(n) && gpu_domain_copy_keys(key_out, n);
}

void gpu_domain_topnodes_invalidate(void)
{
    dd_buf_free(g_topwalk);
    dd_buf_free(g_seg_bounds);
    g_seg_bounds_shadow.clear();
    g_topwalk_valid = 0;
    g_topwalk_ntop  = 0;
    g_walk_n = -1;
}

int gpu_domain_walk_topleaves(const peanokey *keys_host, int n, int n_topnodes, int n_topleaves,
                              int *pleaf_out, unsigned char *leaf_touched_out)
{
    if(n <= 0 || n_topnodes <= 0 || n_topleaves <= 0 || !pleaf_out) {return 0;}
    if(!TopNodes || !gpu_domain_takes(n)) {return 0;}
    const size_t table_bytes = (size_t) n_topnodes * sizeof(GpuTopNodeWalk);
    const size_t pleaf_bytes = (size_t) n * sizeof(int);
    const size_t touch_off = (pleaf_bytes + 15ULL) & ~15ULL;
    const size_t n_words = ((size_t) n_topleaves + 31ULL) / 32ULL;
    const size_t touch_bytes = leaf_touched_out ? n_words * sizeof(uint32_t) : 0;
    const size_t total_bytes = touch_off + touch_bytes;
    if(!keys_host)
      {
        /* The resident path also takes the walk for serial costing. Bound the
         * total of the two scratch reservations, including cache rounding. */
        const size_t table = std::max((size_t) 64 << 10, dd_cache_rounded_bytes(table_bytes));
        const size_t leaves = std::max((size_t) 64 << 10, dd_cache_rounded_bytes(total_bytes));
        const size_t ranks = (size_t) std::max(1, GizmoRanksPerGpu);
        const size_t growth = (g_topwalk.cap < table_bytes ? table : 0) + (g_bulk.cap < total_bytes ? leaves : 0);
        if(table + leaves > (64ULL << 20) / ranks || (growth && !gizmo_gpu_let_hbm_fits(growth))) {return 0;}
      }
    /* Ensure compact TopNodes walk table is cached on device (0 H2D bytes on subsequent light calls). */
    if(!g_topwalk_valid || g_topwalk_ntop != n_topnodes || !g_topwalk.p) {
        struct GpuTopNodeWalk *d_tw = (struct GpuTopNodeWalk *) dd_buf_reserve(
            g_topwalk, table_bytes, "gpu_domain_topwalk");
        if(!d_tw) {return 0;}
        std::vector<struct GpuTopNodeWalk> h_tw;
        try {
            h_tw.resize((size_t) n_topnodes);
        } catch(const std::bad_alloc &) {
            return 0;
        }
        for(int k = 0; k < n_topnodes; k++) {
            h_tw[(size_t) k].Daughter = TopNodes[k].Daughter;
            h_tw[(size_t) k].Leaf     = TopNodes[k].Leaf;
        }
        if(!gizmo_gpu_copy_to_device_staged(d_tw, h_tw.data(), (size_t) n_topnodes * sizeof(struct GpuTopNodeWalk))) {
            return 0;
        }
        g_topwalk_valid = 1;
        g_topwalk_ntop  = n_topnodes;
    }
    const peanokey *d_keys = NULL;
    if(g_keys_n == n && g_keys.p) {
        d_keys = (const peanokey *) g_keys.p;
    } else {
        if(!keys_host) {return 0;}
        peanokey *dk = (peanokey *) dd_buf_reserve(g_keys, (size_t) n * sizeof(peanokey), "gpu_domain_keys");
        if(!dk || !gizmo_gpu_copy_to_device_staged(dk, keys_host, (size_t) n * sizeof(peanokey))) {return 0;}
        d_keys = dk;
        g_keys_n = n;
    }
    char *d_out = (char *) dd_buf_reserve(g_bulk, total_bytes, "gpu_domain_bulk");
    if(!d_out) {return 0;}
    int *d_pleaf = (int *) d_out;
    uint32_t *d_touched_bits = (uint32_t *) (d_out + touch_off);
    const struct GpuTopNodeWalk *tw = (const struct GpuTopNodeWalk *) g_topwalk.p;
    const int ntl = n_topleaves;
    const bool mark_touched = leaf_touched_out != nullptr;
    std::vector<uint32_t> h_touched_bits;
    try {
        if(leaf_touched_out) {h_touched_bits.resize(n_words);}
    } catch(const std::bad_alloc &) {
        return 0;
    }
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
    using CensusSpace = GIZMO_KOKKOS_SHARED_SPACE;
    struct CensusScratch {
        void *data = nullptr;
        ~CensusScratch() {if(data) {Kokkos::kokkos_free<CensusSpace>(data);}}
    } census;
    const OthB0Identity *host_index = oth_b0_light_index();
    OthB0Identity *device_index = nullptr;
    OthB0Member *device_members = nullptr;
    int *device_count = nullptr;
    if(host_index)
    {
        constexpr size_t bytes = sizeof(OthB0Identity) * oth_b0_hash_size
            + sizeof(OthB0Member) * oth_b0_member_limit + sizeof(int);
        static_assert(bytes < 3 * 1024 * 1024, "Bound the census walk scratch");
        try {census.data = Kokkos::kokkos_malloc<CensusSpace>("oth_b0_census", bytes);}
        catch(...) {}   /* diagnostic storage is optional */
        if(census.data)
        {
            device_index = (OthB0Identity *) census.data;
            device_members = (OthB0Member *) (device_index + oth_b0_hash_size);
            device_count = (int *) (device_members + oth_b0_member_limit);
            memcpy(device_index, host_index, sizeof(OthB0Identity) * oth_b0_hash_size);
            *device_count = 0;
        }
    }
    const particle_data *pp = P;
#endif
    const size_t pin_touch_off = (pleaf_bytes + alignof(uint32_t) - 1) & ~(size_t(alignof(uint32_t)) - 1);
    const size_t pin_need_bytes = mark_touched ? (pin_touch_off + touch_bytes) : pleaf_bytes;
    char *pin_buf = dd_pin_small_reserve(pin_need_bytes);
    try {
        Kokkos::DefaultExecutionSpace ex;
        if(leaf_touched_out) {Kokkos::deep_copy(ex,
            Kokkos::View<uint32_t *, DdDev, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_touched_bits, n_words),
            (uint32_t) 0);}
        Kokkos::parallel_for("gpu_domain_walk_topleaves",
            Kokkos::RangePolicy<DdExec>(ex, 0, n),
            KOKKOS_LAMBDA(const int p) {
                const peanokey key = d_keys[p];
                int no = 0;
                peanokey mask = ((peanokey) 7) << (3 * (BITS_PER_DIMENSION - 1));
                int shift = 3 * (BITS_PER_DIMENSION - 1);
                while(tw[no].Daughter >= 0) {
                    no = tw[no].Daughter + (int)((key & mask) >> shift);
                    mask >>= 3;
                    shift -= 3;
                }
                const int leaf = tw[no].Leaf;
                d_pleaf[p] = leaf;
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
                if(device_index && leaf >= 0 &&
                   (oth_b0_sample_leaf(leaf) || oth_b0_find_member(device_index, pp[p].ID, pp[p].ID_child_number) != -1))
                {
                    const int slot = Kokkos::atomic_fetch_add(device_count, 1);
                    if(slot < oth_b0_member_limit) {device_members[slot] = oth_b0_read_member(pp[p], leaf);}
                }
#endif
                if(mark_touched && leaf >= 0 && leaf < ntl) {
                    const uint32_t bit = 1u << ((unsigned int) leaf & 31u);
                    Kokkos::atomic_fetch_or(&d_touched_bits[(unsigned int) leaf >> 5u], bit);
                }
            });
        if(pin_buf) {
            Kokkos::deep_copy(ex,
                Kokkos::View<unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    reinterpret_cast<unsigned char *>(pin_buf), pleaf_bytes),
                Kokkos::View<const unsigned char *, DdDev, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    reinterpret_cast<const unsigned char *>(d_pleaf), pleaf_bytes));
            if(mark_touched) {
                Kokkos::deep_copy(ex,
                    Kokkos::View<unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        reinterpret_cast<unsigned char *>(pin_buf + pin_touch_off), touch_bytes),
                    Kokkos::View<const unsigned char *, DdDev, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        reinterpret_cast<const unsigned char *>(d_touched_bits), touch_bytes));
            }
        }
        ex.fence("gpu_domain_walk_topleaves");
    } catch(...) {
        dd_recover();
        return 0;
    }
    if(gizmo_gpu_check_last_error("gpu_domain_walk_topleaves", n) != 0) {return 0;}
    if(pin_buf) {
        memcpy(pleaf_out, pin_buf, pleaf_bytes);
        if(mark_touched) {memcpy(h_touched_bits.data(), pin_buf + pin_touch_off, touch_bytes);}
    } else if(!gizmo_gpu_copy_from_device_staged(pleaf_out, d_pleaf, pleaf_bytes)
       || (mark_touched && !gizmo_gpu_copy_from_device_staged(h_touched_bits.data(), d_touched_bits, touch_bytes))) {
        return 0;
    }
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
    if(host_index) {oth_b0_light_gpu_members(device_members, device_count ? *device_count : -1);}
#endif
    g_walk_n = n;
    for(int l = 0; mark_touched && l < ntl; l++) {
        leaf_touched_out[l] = (unsigned char)((h_touched_bits[(size_t) l >> 5u] >> ((unsigned int) l & 31u)) & 1u);
    }
    return 1;
}


int gpu_domain_copy_leaves_to_host(int *pleaf_out, int n)
{
    if(!pleaf_out || n <= 0 || g_walk_n != n || !g_bulk.p) {return 0;}
    return gizmo_gpu_copy_from_device_staged(pleaf_out, g_bulk.p, (size_t) n * sizeof(int)) ? 1 : 0;
}

namespace {

static_assert(TIMEBINS <= 63, "active_timebin_mask assumes TIMEBINS <= 63");

struct DomainCostTotalsAcc {
    double sums[5];
    double extra_all;
    double subcycle_total;
    long long cooling_hinted_count;
    long long cooling_gas_count;
    int    ntype[6];

    KOKKOS_INLINE_FUNCTION DomainCostTotalsAcc() {
        for(int k = 0; k < 5; k++) {sums[k] = 0.0;}
        extra_all = 0.0;
        subcycle_total = 0.0;
        cooling_hinted_count = 0LL;
        cooling_gas_count = 0LL;
        for(int k = 0; k < 6; k++) {ntype[k] = 0;}
    }
    KOKKOS_INLINE_FUNCTION void operator+=(const DomainCostTotalsAcc &rhs) {
        for(int k = 0; k < 5; k++) {sums[k] += rhs.sums[k];}
        extra_all += rhs.extra_all;
        subcycle_total += rhs.subcycle_total;
        cooling_hinted_count += rhs.cooling_hinted_count;
        cooling_gas_count += rhs.cooling_gas_count;
        for(int k = 0; k < 6; k++) {ntype[k] += rhs.ntype[k];}
    }
};

struct DomainLastKMap {
    signed char map[TIMEBINS];
    KOKKOS_INLINE_FUNCTION int lookup(int bin, int ntb) const {
        if(bin >= 0 && bin < TIMEBINS) {return (int) map[bin];}
        return (bin < 0 && ntb > 0) ? (ntb - 1) : -1;
    }
};

struct DomainSubBandMap {
    signed char map[TIMEBINS];
    KOKKOS_INLINE_FUNCTION int lookup(int bin, int nsub) const {
        if(nsub <= 0 || bin < 0 || bin >= TIMEBINS) {return -1;}
        const int b = (int) map[bin];
        return (b >= 0 && b < nsub) ? b : -1;
    }
};

KOKKOS_INLINE_FUNCTION int dd_work_bin(signed char min_bin, int timebin)
{
    return (min_bin >= 0 && (int) min_bin < timebin) ? (int) min_bin : timebin;
}

static bool dd_ensure_topwalk_cached(int n_topnodes, size_t max_bytes_budget)
{
    if(!TopNodes || n_topnodes <= 0) {return false;}
    const size_t table_bytes = (size_t) n_topnodes * sizeof(GpuTopNodeWalk);
    if(g_topwalk_valid && g_topwalk_ntop == n_topnodes && g_topwalk.p) {return true;}
    const size_t table_rounded = std::max((size_t) 64 << 10, dd_cache_rounded_bytes(table_bytes));
    if(table_rounded > max_bytes_budget) {return false;}
    const size_t growth = (g_topwalk.cap < table_bytes) ? table_rounded : 0;
    if(growth && !gizmo_gpu_let_hbm_fits(growth)) {return false;}
    auto *d_tw = static_cast<GpuTopNodeWalk *>(dd_buf_reserve(g_topwalk, table_bytes, "gpu_domain_topwalk"));
    if(!d_tw) {return false;}
    std::vector<GpuTopNodeWalk> h_tw;
    try {h_tw.resize((size_t) n_topnodes);} catch(const std::bad_alloc &) {return false;}
    for(int k = 0; k < n_topnodes; k++) {
        h_tw[(size_t) k].Daughter = TopNodes[k].Daughter;
        h_tw[(size_t) k].Leaf     = TopNodes[k].Leaf;
    }
    if(!gizmo_gpu_copy_to_device_staged(d_tw, h_tw.data(), table_bytes)) {return false;}
    g_topwalk_valid = 1;
    g_topwalk_ntop  = n_topnodes;
    return true;
}

} /* anonymous namespace */

int gpu_domain_cost_totals(int n, int prepay, int grnr, uint64_t active_timebin_mask,
                           int subcycle_ref_bin, struct GpuDomainCostTotals *out)
{
    if(!out || n <= 0 || !gpu_domain_takes(n)) {return 0;}
#if defined(GALSF) && !defined(CHIMES) && !defined(GIZMO_TIMESTEP_STELLAR_AGE_DEVICE)
    (void) prepay; (void) grnr; (void) active_timebin_mask; (void) subcycle_ref_bin;
    return 0;
#else
    try {GIZMO_GPU_ENSURE_ALL_FRESH();} catch(...) {dd_recover(); return 0;}
    struct particle_data *pp = P;
    struct gas_cell_data *cp = CellP;
#if (defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)) || defined(DOMAIN_COOLING_WORK_BALANCED) || defined(DOMAIN_GRAV_BANDS_BALANCED)
    constexpr int bin_has_sub =
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)
        2;
#else
        0;
#endif
    constexpr int bin_has_cool =
#ifdef DOMAIN_COOLING_WORK_BALANCED
        1;
#else
        0;
#endif
    constexpr int bin_has_grav =
#ifdef DOMAIN_GRAV_BANDS_BALANCED
#if defined(GALSF) && !defined(CHIMES)
        2;
#else
        1;
#endif
#else
        0;
#endif
    constexpr int bin_off_cool  = bin_has_sub * TIMEBINS;
    constexpr int bin_off_grav  = (bin_has_sub + bin_has_cool) * TIMEBINS;
    constexpr int bin_off_extra = (bin_has_sub + bin_has_cool + 1) * TIMEBINS;
    constexpr int n_bin_vecs = bin_has_sub + bin_has_cool + bin_has_grav;
    const size_t bin_tot_elems = (size_t) n_bin_vecs * (size_t) TIMEBINS;
    const size_t bin_tot_bytes = bin_tot_elems * sizeof(double);
    double *d_gas_bin = static_cast<double *>(dd_buf_reserve(g_small, bin_tot_bytes, "gpu_domain_small"));
    if(!d_gas_bin) {return 0;}
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)
    double *d_sub_bin    = d_gas_bin;
    double *d_sub_hi_bin = d_gas_bin + TIMEBINS;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    double *d_cool_bin = d_gas_bin + bin_off_cool;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    double *d_grav_bin = d_gas_bin + bin_off_grav;
#if defined(GALSF) && !defined(CHIMES)
    double *d_extra_bin = d_gas_bin + bin_off_extra;
#endif
#endif
    (void) bin_off_cool; (void) bin_off_grav; (void) bin_off_extra;
#endif
    DomainCostTotalsAcc total;
#if (defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)) || defined(DOMAIN_COOLING_WORK_BALANCED) || defined(DOMAIN_GRAV_BANDS_BALANCED)
    char *pin_bin = dd_pin_small_reserve(bin_tot_bytes);
    bool pin_bin_copied = false;
#endif
    try {
        Kokkos::DefaultExecutionSpace ex;
        Kokkos::parallel_reduce("gpu_domain_cost_totals",
            Kokkos::RangePolicy<DdExec>(ex, 0, n),
            KOKKOS_LAMBDA(const int i, DomainCostTotalsAcc &acc) {
#ifdef SUBFIND
                if(grnr >= 0 && pp[i].GrNr != grnr) {return;}
#else
                (void) grnr;
#endif
                const int type = (int) pp[i].Type;
                if(type >= 0 && type < 6) {acc.ntype[type] += 1;}
                const double gw = (double) pp[i].GravWork;
                acc.sums[2] += 0.1 + gw;
                acc.sums[4] += gw;
#if defined(GALSF) && !defined(CHIMES)
                const double ew = (double) pp[i].ExtraWorkEstimate;
                acc.sums[4] += ew;
                acc.extra_all += ew;
                if(ew > 0.0) {
                    double sw = 0.0;
                    if(is_galsf_stellar_candidate_type(type, All.ComovingIntegrationOn) && pp[i].Mass > 0) {
                        const double age = evaluate_stellar_age_Gyr_core(i, pp);
                        sw = (age > 0.1) ? 3.125 : ((age > 0.035) ? 5.0 : 10.0);
                    }
                    acc.sums[0] += sw * gw;
                    acc.sums[1] += ew;
                }
#endif
                if(type == 0) {
                    const double hw = (double) cp[i].HydroWorkEstimate;
                    acc.sums[4] += hw;
                    acc.sums[3] += hw;
                    const int tb = (int) pp[i].TimeBin;
                    if(prepay && tb >= 0 && tb < 64 && (((active_timebin_mask >> tb) & 1ULL) != 0ULL)) {
                        acc.sums[3] += domain_gas_work_weight_core(i, pp, cp);
                    }
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                    acc.subcycle_total += domain_subcycle_work_core(i, pp, cp, subcycle_ref_bin);
#else
                    (void) subcycle_ref_bin;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
                    acc.cooling_gas_count += 1LL;
                    acc.cooling_hinted_count += (long long) domain_cooling_hinted_core(cp[i].CoolingEvalBucket);
#endif
                }
            }, total);
#if (defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)) || defined(DOMAIN_COOLING_WORK_BALANCED) || defined(DOMAIN_GRAV_BANDS_BALANCED)
        Kokkos::deep_copy(ex, Kokkos::View<double *, DdDev, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_gas_bin, bin_tot_elems), 0.0);
        using SubTeamPolicy = Kokkos::TeamPolicy<DdExec>;
        using SubScratchView = Kokkos::View<double *, typename DdExec::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
        constexpr int sub_team_size = 256;
        constexpr int sub_items_per_thread = 4;
#else
        constexpr int sub_team_size = 1;
        constexpr int sub_items_per_thread = 1024;
#endif
        const int sub_chunk = sub_team_size * sub_items_per_thread;
        const int sub_n_teams = (n + sub_chunk - 1) / sub_chunk;
        SubTeamPolicy sub_policy(ex, sub_n_teams, sub_team_size);
        sub_policy.set_scratch_size(0, Kokkos::PerTeam(SubScratchView::shmem_size((int) bin_tot_elems)));
        Kokkos::parallel_for("gpu_domain_bin_totals", sub_policy,
            KOKKOS_LAMBDA(const SubTeamPolicy::member_type &team) {
                SubScratchView s_bin(team.team_scratch(0), (int) bin_tot_elems);
                for(int k = team.team_rank(); k < (int) bin_tot_elems; k += team.team_size()) {s_bin(k) = 0.0;}
                team.team_barrier();
                const int base = team.league_rank() * sub_chunk;
                const int end = (base + sub_chunk < n) ? (base + sub_chunk) : n;
                for(int i = base + team.team_rank(); i < end; i += team.team_size()) {
#ifdef SUBFIND
                    if(grnr >= 0 && pp[i].GrNr != grnr) {continue;}
#else
                    (void) grnr;
#endif
                    const int tb = (int) pp[i].TimeBin;
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                    {
                        const int gb = domain_work_bin_core((int) pp[i].MinGravWorkBin, tb);
                        if(gb >= 0 && gb < TIMEBINS) {
                            Kokkos::atomic_add(&s_bin(bin_off_grav + gb), 0.1 + (double) pp[i].GravWork);
                        }
#if defined(GALSF) && !defined(CHIMES)
                        const double ew = (double) pp[i].ExtraWorkEstimate;
                        if(ew > 0.0) {
                            const int eb = domain_work_bin_core((int) pp[i].MinExtraWorkBin, tb);
                            if(eb >= 0 && eb < TIMEBINS) {
                                Kokkos::atomic_add(&s_bin(bin_off_extra + eb), ew);
                            }
                        }
#endif
                    }
#endif
                    if(pp[i].Type != 0) {continue;}
                    if(tb < 0 || tb >= TIMEBINS) {continue;}
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)
                    const double base_w = domain_subcycle_base_raw_work_core(i, pp, cp);
                    if(base_w > 0.0) {
                        const double rw = domain_subcycle_raw_work_from_base(i, pp, cp, base_w);
                        Kokkos::atomic_add(&s_bin(tb), rw);
                        const double rhi = domain_subcycle_hifreq_raw_work_from_base(base_w, rw);
                        if(rhi > 0.0) {Kokkos::atomic_add(&s_bin(TIMEBINS + tb), rhi);}
                    }
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
                    const double cw = domain_cooling_raw_work_from_bucket(cp[i].CoolingEvalBucket);
                    if(cw > 0.0) {Kokkos::atomic_add(&s_bin(bin_off_cool + tb), cw);}
#endif
                }
                team.team_barrier();
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)
                for(int k = team.team_rank(); k < TIMEBINS; k += team.team_size()) {
                    if(s_bin(k) != 0.0) {Kokkos::atomic_add(&d_sub_bin[k], s_bin(k));}
                    const double hv = s_bin(TIMEBINS + k);
                    if(hv != 0.0) {Kokkos::atomic_add(&d_sub_hi_bin[k], hv);}
                }
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
                for(int k = team.team_rank(); k < TIMEBINS; k += team.team_size()) {
                    const double cv = s_bin(bin_off_cool + k);
                    if(cv != 0.0) {Kokkos::atomic_add(&d_cool_bin[k], cv);}
                }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                for(int k = team.team_rank(); k < TIMEBINS; k += team.team_size()) {
                    const double gv = s_bin(bin_off_grav + k);
                    if(gv != 0.0) {Kokkos::atomic_add(&d_grav_bin[k], gv);}
#if defined(GALSF) && !defined(CHIMES)
                    const double ev = s_bin(bin_off_extra + k);
                    if(ev != 0.0) {Kokkos::atomic_add(&d_extra_bin[k], ev);}
#endif
                }
#endif
            });
#endif
#if (defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)) || defined(DOMAIN_COOLING_WORK_BALANCED) || defined(DOMAIN_GRAV_BANDS_BALANCED)
        if(pin_bin) {
            using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
            Kokkos::deep_copy(ex,
                Kokkos::View<double *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(reinterpret_cast<double *>(pin_bin), bin_tot_bytes / sizeof(double)),
                Kokkos::View<const double *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(d_gas_bin, bin_tot_bytes / sizeof(double)));
            pin_bin_copied = true;
        }
#endif
        ex.fence("gpu_domain_cost_totals");
    } catch(...) {
        dd_recover();
        return 0;
    }
    if(gizmo_gpu_check_last_error("gpu_domain_cost_totals", n) != 0) {return 0;}
#if (defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)) || defined(DOMAIN_COOLING_WORK_BALANCED) || defined(DOMAIN_GRAV_BANDS_BALANCED)
    double h_gas_bin[n_bin_vecs * TIMEBINS];
    if(pin_bin_copied) {
        memcpy(h_gas_bin, g_pin_small_d2h, bin_tot_bytes);
    } else if(!gizmo_gpu_copy_from_device_staged(h_gas_bin, d_gas_bin, bin_tot_bytes)) {return 0;}
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)
    memcpy(out->subcycle_raw_by_bin,        h_gas_bin,            (size_t) TIMEBINS * sizeof(double));
    memcpy(out->subcycle_hifreq_raw_by_bin, h_gas_bin + TIMEBINS, (size_t) TIMEBINS * sizeof(double));
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    memcpy(out->cooling_raw_by_bin, h_gas_bin + bin_off_cool, (size_t) TIMEBINS * sizeof(double));
    out->cooling_hinted_count = total.cooling_hinted_count;
    out->cooling_gas_count    = total.cooling_gas_count;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    memcpy(out->grav_raw_by_bin, h_gas_bin + bin_off_grav, (size_t) TIMEBINS * sizeof(double));
#if defined(GALSF) && !defined(CHIMES)
    memcpy(out->extra_raw_by_bin, h_gas_bin + bin_off_extra, (size_t) TIMEBINS * sizeof(double));
#endif
#endif
#endif
    for(int k = 0; k < 5; k++) {out->sums[k] = total.sums[k];}
    out->extra_all = total.extra_all;
    out->subcycle_total = total.subcycle_total;
    for(int k = 0; k < 6; k++) {out->ntype[k] = total.ntype[k];}
    return 1;
#endif
}

int gpu_domain_timebin_totals(int n, int prepay, int grnr, uint64_t active_timebin_mask,
                              double stellar_prior_scale, int ntb, const int *last_k_for_bin,
                              double *grav_out, double *hydro_out)
{
#if (DOMAIN_TIMEBINS == 1)
    if(n <= 0 || ntb <= 0 || ntb > TIMEBINS || !last_k_for_bin || !grav_out || !hydro_out || !gpu_domain_takes(n)) {return 0;}
    try {GIZMO_GPU_ENSURE_ALL_FRESH();} catch(...) {dd_recover(); return 0;}
    DomainLastKMap lk = {};
    for(int b = 0; b < TIMEBINS; b++) {lk.map[b] = (signed char) last_k_for_bin[b];}
    const size_t tb_bytes = 2 * (size_t) ntb * sizeof(double);
    double *d_tb = static_cast<double *>(dd_buf_reserve(g_small, tb_bytes, "gpu_domain_small"));
    if(!d_tb) {return 0;}
    double *d_grav = d_tb;
    double *d_hydro = d_tb + ntb;
    struct particle_data *pp = P;
    struct gas_cell_data *cp = CellP;
    using TeamPolicy = Kokkos::TeamPolicy<DdExec>;
    using ScratchView = Kokkos::View<double *, typename DdExec::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    constexpr int team_size = 256;
    constexpr int items_per_thread = 4;
#else
    constexpr int team_size = 1;
    constexpr int items_per_thread = 1024;
#endif
    const int chunk = team_size * items_per_thread;
    const int n_teams = (n + chunk - 1) / chunk;
    try {
        Kokkos::DefaultExecutionSpace ex;
        Kokkos::deep_copy(ex, Kokkos::View<double *, DdDev, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_tb, 2 * (size_t) ntb), 0.0);
        TeamPolicy policy(ex, n_teams, team_size);
        policy.set_scratch_size(0, Kokkos::PerTeam(ScratchView::shmem_size(2 * ntb)));
        Kokkos::parallel_for("gpu_domain_timebin_totals", policy,
            KOKKOS_LAMBDA(const TeamPolicy::member_type &team) {
                ScratchView s_tb(team.team_scratch(0), 2 * ntb);
                double *s_g = s_tb.data();
                double *s_h = s_tb.data() + ntb;
                for(int k = team.team_rank(); k < 2 * ntb; k += team.team_size()) {s_tb(k) = 0.0;}
                team.team_barrier();
                const int base = team.league_rank() * chunk;
                const int end = (base + chunk < n) ? (base + chunk) : n;
                for(int i = base + team.team_rank(); i < end; i += team.team_size()) {
#ifdef SUBFIND
                    if(grnr >= 0 && pp[i].GrNr != grnr) {continue;}
#else
                    (void) grnr;
#endif
                    const int type = (int) pp[i].Type;
                    const int tb = (int) pp[i].TimeBin;
                    const double gw = 0.1 + (double) pp[i].GravWork;
                    const int lg = lk.lookup(dd_work_bin(pp[i].MinGravWorkBin, tb), ntb);
                    if(lg >= 0) {Kokkos::atomic_add(&s_g[lg], gw);}
#if defined(GALSF) && !defined(CHIMES)
                    const double sw = stellar_prior_scale * (double) pp[i].ExtraWorkEstimate;
                    if(sw > 0.0) {
                        const int ls = lk.lookup(dd_work_bin(pp[i].MinExtraWorkBin, tb), ntb);
                        if(ls >= 0) {Kokkos::atomic_add(&s_g[ls], sw);}
                    }
#else
                    (void) stellar_prior_scale;
#endif
                    if(type == 0) {
                        double hw = (double) cp[i].HydroWorkEstimate;
                        if(prepay && tb >= 0 && tb < 64 && (((active_timebin_mask >> tb) & 1ULL) != 0ULL)) {
                            hw += domain_gas_work_weight_core(i, pp, cp);
                        }
                        const int lh = lk.lookup(dd_work_bin(cp[i].MinHydroWorkBin, tb), ntb);
                        if(lh >= 0) {Kokkos::atomic_add(&s_h[lh], hw);}
                    }
                }
                team.team_barrier();
                for(int k = team.team_rank(); k < ntb; k += team.team_size()) {
                    if(s_g[k] != 0.0) {Kokkos::atomic_add(&d_grav[k], s_g[k]);}
                    if(s_h[k] != 0.0) {Kokkos::atomic_add(&d_hydro[k], s_h[k]);}
                }
            });
        ex.fence("gpu_domain_timebin_totals");
    } catch(...) {
        dd_recover();
        return 0;
    }
    if(gizmo_gpu_check_last_error("gpu_domain_timebin_totals", n) != 0) {return 0;}
    std::vector<double> h_tb((size_t)(2 * ntb), 0.0);
    if(!gizmo_gpu_copy_from_device_staged(h_tb.data(), d_tb, tb_bytes)) {return 0;}
    for(int k = 0; k < ntb; k++) {
        grav_out[k] = h_tb[(size_t) k];
        hydro_out[k] = h_tb[(size_t)(ntb + k)];
    }
    return 1;
#else
    (void) n; (void) prepay; (void) grnr; (void) active_timebin_mask; (void) stellar_prior_scale;
    (void) ntb; (void) last_k_for_bin; (void) grav_out; (void) hydro_out;
    return 0;
#endif
}

int gpu_domain_sumcost_fits(int n, int n_topnodes, int n_topleaves, int ntb, int n_sub_bands, int n_cool_bands,
                            int n_grav_bands)
{
    if(n <= 0 || n_topnodes <= 0 || n_topleaves <= 0 || !gpu_domain_takes(n)) {return 0;}
    const size_t ranks = (size_t) std::max(1, GizmoRanksPerGpu);
    const size_t total_budget = (96ULL << 20) / ranks;
    const size_t table_bytes = (size_t) n_topnodes * sizeof(GpuTopNodeWalk);
    const size_t table_rounded = std::max((size_t) 64 << 10, dd_cache_rounded_bytes(table_bytes));
    if(table_rounded > total_budget) {return 0;}
    const size_t pleaf_bytes = (size_t) n * sizeof(int);
    const int nsub = std::max(0, std::min(DOMAIN_MAX_SUBCYCLE_BANDS, n_sub_bands));
    const int ncool = std::max(0, std::min(DOMAIN_MAX_COOLING_BANDS, n_cool_bands));
    const int ngrav = std::max(0, std::min(DOMAIN_MAX_GRAV_BANDS, n_grav_bands));
    const size_t n_dbl_slots = (size_t)(2 + nsub + ncool + ngrav + 2 * std::max(0, ntb)) * (size_t) n_topleaves;
    const size_t dbl_bytes = n_dbl_slots * sizeof(double);
    const size_t flt_bytes = n_dbl_slots * sizeof(float);
    const size_t cnt_bytes = 2 * (size_t) n_topleaves * sizeof(int);
    const size_t flt_off = (dbl_bytes + 15ULL) & ~15ULL;
    const size_t cnt_off = (flt_off + flt_bytes + 15ULL) & ~15ULL;
    const size_t hist_bytes = cnt_off + cnt_bytes;
    const size_t pleaf_rounded = std::max((size_t) 64 << 10, dd_cache_rounded_bytes(pleaf_bytes));
    const size_t hist_rounded  = std::max((size_t) 64 << 10, dd_cache_rounded_bytes(hist_bytes));
    if(pleaf_rounded + hist_rounded > total_budget) {return 0;}
    const size_t growth = ((g_topwalk.cap < table_bytes && !(g_topwalk_valid && g_topwalk_ntop == n_topnodes && g_topwalk.p)) ? table_rounded : 0)
                        + (g_bulk.cap < pleaf_bytes ? pleaf_rounded : 0)
                        + (g_hist.cap < hist_bytes  ? hist_rounded  : 0);
    if(growth && !gizmo_gpu_let_hbm_fits(growth)) {return 0;}
    return 1;
}

int gpu_domain_sumcost_leaves_device(const struct GpuDomainSumCostParams *params, bool defer_fence)
{
    g_hist_state.valid = false;
    g_hist_fence_pending = false;
    if(!params || params->n <= 0 || params->n_topnodes <= 0 || params->n_topleaves <= 0) {return 0;}
    const int n = params->n;
    const int ntl = params->n_topleaves;
    if(!gpu_domain_takes(n) || g_keys_n != n || !g_keys.p) {return 0;}
#if (DOMAIN_TIMEBINS == 1)
    const int ntb = params->ntb;
    if(ntb <= 0 || ntb > TIMEBINS || !params->last_k_for_bin) {return 0;}
    DomainLastKMap lk = {};
    for(int b = 0; b < TIMEBINS; b++) {lk.map[b] = (signed char) params->last_k_for_bin[b];}
#else
    const int ntb = 0;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    const int nsub_req = params->n_sub_bands;
    const int nsub = (nsub_req > 0) ? std::min(DOMAIN_MAX_SUBCYCLE_BANDS, nsub_req) : 0;
    const bool have_sub = (nsub > 0);
    const bool sub_multi = (nsub > 1);
    const int nsub_tot = sub_multi
        ? ((params->n_sub_total_bands > 0 && params->n_sub_total_bands <= nsub) ? params->n_sub_total_bands : nsub)
        : nsub;
    const int nsub_hi = sub_multi ? (nsub - nsub_tot) : 0;
    if(sub_multi && !params->sub_band_for_bin) {return 0;}
    if(nsub_hi > 0 && !params->sub_hi_band_for_bin) {return 0;}
    DomainSubBandMap sb_map = {};
    DomainSubBandMap sb_hi_map = {};
    if(sub_multi) {
        for(int b = 0; b < TIMEBINS; b++) {sb_map.map[b] = params->sub_band_for_bin[b];}
        if(nsub_hi > 0) {
            for(int b = 0; b < TIMEBINS; b++) {sb_hi_map.map[b] = params->sub_hi_band_for_bin[b];}
        }
    }
    const int add_sub_to_work = params->add_subcycle_to_work;
#else
    const int nsub = 0;
    const int nsub_tot = 0;
    const int nsub_hi = 0;
    const bool have_sub = false;
    const bool sub_multi = false;
    const int add_sub_to_work = 0;
    DomainSubBandMap sb_map = {};
    DomainSubBandMap sb_hi_map = {};
    (void) sb_map; (void) sb_hi_map; (void) add_sub_to_work; (void) sub_multi; (void) nsub_tot; (void) nsub_hi;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    const int ncool_req = params->n_cool_bands;
    const int ncool = (ncool_req > 0) ? std::min(DOMAIN_MAX_COOLING_BANDS, ncool_req) : 0;
    const bool have_cool = (ncool > 0);
    if(have_cool && !params->cool_band_for_bin) {return 0;}
    DomainSubBandMap cb_map = {};
    if(have_cool) {
        for(int b = 0; b < TIMEBINS; b++) {cb_map.map[b] = params->cool_band_for_bin[b];}
    }
    const int add_cool_to_work = params->add_cooling_to_work;
#else
    const int ncool = 0;
    const bool have_cool = false;
    const int add_cool_to_work = 0;
    DomainSubBandMap cb_map = {};
    (void) cb_map; (void) add_cool_to_work;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    const int ngrav_req = params->n_grav_bands;
    const int ngrav = (ngrav_req > 0) ? std::min(DOMAIN_MAX_GRAV_BANDS, ngrav_req) : 0;
    const bool have_grav = (ngrav > 0);
    if(have_grav && !params->grav_band_for_bin) {return 0;}
    DomainSubBandMap gb_map = {};
    if(have_grav) {
        for(int b = 0; b < TIMEBINS; b++) {gb_map.map[b] = params->grav_band_for_bin[b];}
    }
#else
    const int ngrav = 0;
    const bool have_grav = false;
    DomainSubBandMap gb_map = {};
    (void) gb_map;
#endif
    const size_t ranks = (size_t) std::max(1, GizmoRanksPerGpu);
    const size_t total_budget = (96ULL << 20) / ranks;
    if(!dd_ensure_topwalk_cached(params->n_topnodes, total_budget)) {return 0;}

    const size_t pleaf_bytes = (size_t) n * sizeof(int);
    const size_t n_dbl_slots = (size_t)(2 + nsub + ncool + ngrav + 2 * ntb) * (size_t) ntl;
    const size_t dbl_bytes = n_dbl_slots * sizeof(double);
    const size_t flt_bytes = n_dbl_slots * sizeof(float);
    const size_t cnt_bytes = 2 * (size_t) ntl * sizeof(int);
    const size_t dbl_off = 0;
    const size_t flt_off = (dbl_bytes + 15ULL) & ~15ULL;
    const size_t cnt_off = (flt_off + flt_bytes + 15ULL) & ~15ULL;
    const size_t hist_bytes = cnt_off + cnt_bytes;
    const size_t pleaf_rounded = std::max((size_t) 64 << 10, dd_cache_rounded_bytes(pleaf_bytes));
    const size_t hist_rounded  = std::max((size_t) 64 << 10, dd_cache_rounded_bytes(hist_bytes));
    const size_t growth = (g_bulk.cap < pleaf_bytes ? pleaf_rounded : 0)
                        + (g_hist.cap < hist_bytes  ? hist_rounded  : 0);
    if(pleaf_rounded + hist_rounded > total_budget || (growth && !gizmo_gpu_let_hbm_fits(growth))) {return 0;}

    try {GIZMO_GPU_ENSURE_ALL_FRESH();} catch(...) {dd_recover(); return 0;}
    int *d_pleaf = static_cast<int *>(dd_buf_reserve(g_bulk, pleaf_bytes, "gpu_domain_bulk"));
    char *d_hist_raw = static_cast<char *>(dd_buf_reserve(g_hist, hist_bytes, "gpu_domain_hist"));
    if(!d_pleaf || !d_hist_raw) {return 0;}

    double *d_dbl = reinterpret_cast<double *>(d_hist_raw + dbl_off);
    float  *d_flt = reinterpret_cast<float  *>(d_hist_raw + flt_off);
    int    *d_cnt = reinterpret_cast<int    *>(d_hist_raw + cnt_off);
    double *d_work     = d_dbl;
    double *d_work_gas = d_work + ntl;
    double *d_work_sub = have_sub ? (d_work_gas + ntl) : nullptr;
    double *d_after_sub = have_sub ? (d_work_sub + (size_t) nsub * (size_t) ntl) : (d_work_gas + ntl);
    double *d_work_cool = have_cool ? d_after_sub : nullptr;
    double *d_after_cool = have_cool ? (d_work_cool + (size_t) ncool * (size_t) ntl) : d_after_sub;
    double *d_work_grav = have_grav ? d_after_cool : nullptr;
#if (DOMAIN_TIMEBINS == 1)
    double *d_bin_grav  = have_grav ? (d_work_grav + (size_t) ngrav * (size_t) ntl) : d_after_cool;
    double *d_bin_hydro = d_bin_grav + (size_t) ntb * (size_t) ntl;
#endif
    int *d_count     = d_cnt;
    int *d_count_gas = d_cnt + ntl;

    const GpuTopNodeWalk *tw = static_cast<const GpuTopNodeWalk *>(g_topwalk.p);
    const peanokey *d_keys   = static_cast<const peanokey *>(g_keys.p);
    struct particle_data *pp = P;
    struct gas_cell_data *cp = CellP;
    const int prepay = params->prepay;
    const int grnr = params->grnr;
    const uint64_t active_mask = params->active_timebin_mask;
    const double inv_grav = params->inv_grav_total;
    const double inv_hydro = params->inv_hydro_total;
    const double stellar_scale = params->stellar_prior_scale;
    const double sub_norm = params->subcycle_norm_factor;
    const int sub_ref_bin = params->subcycle_ref_bin;
    const double cool_norm = params->cooling_norm_factor;
    const int cool_ref_bin = params->cooling_ref_bin;

    try {
        Kokkos::DefaultExecutionSpace ex;
        Kokkos::deep_copy(ex, Kokkos::View<double *, DdDev, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_dbl, n_dbl_slots), 0.0);
        Kokkos::deep_copy(ex, Kokkos::View<int *, DdDev, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cnt, 2 * (size_t) ntl), 0);
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
        /* Peano-sorted P[] puts 64 consecutive particles in the same top-leaf ~94% of the time.
         * Coalesce in 64-lane team LDS before global atomics so double CAS loops never serialize 64x. */
        using SumTeamPolicy = Kokkos::TeamPolicy<DdExec>;
        using SumScratchDbl = Kokkos::View<double *, typename DdExec::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        using SumScratchInt = Kokkos::View<int *, typename DdExec::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        constexpr int TEAM = 64;
        const int n_teams = (n + TEAM - 1) / TEAM;
        const int n_sub_lds = sub_multi ? nsub : 0;
        const int n_cool_lds = have_cool ? ncool : 0;
        const int n_grav_lds = have_grav ? ngrav : 0;
        const int n_sdbl = 3 * TEAM + n_sub_lds + n_cool_lds + n_grav_lds + 2 * ntb;
        const int n_sint = 3 * TEAM + 1;
        SumTeamPolicy policy(ex, n_teams, TEAM);
        policy.set_scratch_size(0, Kokkos::PerTeam(SumScratchDbl::shmem_size(n_sdbl) + SumScratchInt::shmem_size(n_sint)));
        Kokkos::parallel_for("gpu_domain_sumcost_leaves", policy,
            KOKKOS_LAMBDA(const SumTeamPolicy::member_type &team) {
                SumScratchDbl sdbl(team.team_scratch(0), n_sdbl);
                SumScratchInt sint(team.team_scratch(0), n_sint);
                double *s_w    = sdbl.data();
                double *s_wg   = s_w + TEAM;
                double *s_ws   = s_wg + TEAM;
                double *s_sub_b = s_ws + TEAM;
                double *s_cool_b = s_sub_b + n_sub_lds;
                double *s_grav_b = s_cool_b + n_cool_lds;
#if (DOMAIN_TIMEBINS == 1)
                double *s_bg   = s_grav_b + n_grav_lds;
                double *s_bh   = s_bg + ntb;
#else
                (void) s_cool_b; (void) s_grav_b;
#endif
                int *s_leaf = sint.data();
                int *s_cnt  = s_leaf + TEAM;
                int *s_cgas = s_cnt + TEAM;
                int *s_unif = s_cgas + TEAM;

                const int r = team.team_rank();
                const int p = team.league_rank() * TEAM + r;
                int leaf = -1;
                double w_tot = 0.0, hw = 0.0, sub_w = 0.0, sub_hi_w = 0.0, cool_w = 0.0;
                double gw_band = 0.0, sw_band = 0.0;
                int cnt = 0, cgas = 0;
                int sb = -1, sb_hi = -1, cb = -1, gb = -1, sb_g = -1;
#if (DOMAIN_TIMEBINS == 1)
                int lg = -1, ls = -1, lh = -1;
                double gw_b = 0.0, sw_b = 0.0;
#endif
                if(p < n) {
                    bool skip = false;
#ifdef SUBFIND
                    if(grnr >= 0 && pp[p].GrNr != grnr) {skip = true;}
#else
                    (void) grnr;
#endif
                    if(skip) {
                        d_pleaf[p] = -1;
                    } else {
                        const peanokey key = d_keys[p];
                        int no = 0;
                        peanokey mask = ((peanokey) 7) << (3 * (BITS_PER_DIMENSION - 1));
                        int shift = 3 * (BITS_PER_DIMENSION - 1);
                        while(tw[no].Daughter >= 0) {
                            no = tw[no].Daughter + (int)((key & mask) >> shift);
                            mask >>= 3;
                            shift -= 3;
                        }
                        const int lf = tw[no].Leaf;
                        d_pleaf[p] = lf;
                        if(lf >= 0 && lf < ntl) {
                            leaf = lf;
                            cnt = 1;
                            const int type = (int) pp[p].Type;
                            const int tb   = (int) pp[p].TimeBin;
                            const double gw = 0.1 + (double) pp[p].GravWork;
#if defined(GALSF) && !defined(CHIMES)
                            const double sw = stellar_scale * (double) pp[p].ExtraWorkEstimate;
#else
                            const double sw = 0.0;
                            (void) stellar_scale;
#endif
                            if(type == 0) {
                                cgas = 1;
                                hw = (double) cp[p].HydroWorkEstimate;
                                if(prepay && tb >= 0 && tb < 64 && (((active_mask >> tb) & 1ULL) != 0ULL)) {
                                    hw += domain_gas_work_weight_core(p, pp, cp);
                                }
                            }
#if (DOMAIN_TIMEBINS == 1)
                            (void) inv_grav; (void) inv_hydro;
                            gw_b = gw;
                            sw_b = sw;
                            lg = lk.lookup(dd_work_bin(pp[p].MinGravWorkBin, tb), ntb);
                            if(sw > 0.0) {
#if defined(GALSF) && !defined(CHIMES)
                                ls = lk.lookup(dd_work_bin(pp[p].MinExtraWorkBin, tb), ntb);
#else
                                ls = lk.lookup(tb, ntb);
#endif
                            }
                            if(type == 0) {
                                lh = lk.lookup(dd_work_bin(cp[p].MinHydroWorkBin, tb), ntb);
                            }
#else
                            w_tot = (gw + sw) * inv_grav + hw * inv_hydro;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                            if(d_work_sub && type == 0 && sub_norm > 0.0) {
                                if(sub_multi) {
                                    const double base_s = domain_subcycle_base_raw_work_core(p, pp, cp);
                                    if(base_s > 0.0) {
                                        const double raw_s = domain_subcycle_raw_work_from_base(p, pp, cp, base_s);
                                        sub_w = raw_s;
                                        sb = sb_map.lookup(tb, nsub_tot);
                                        if(nsub_hi > 0) {
                                            const double raw_shi = domain_subcycle_hifreq_raw_work_from_base(base_s, raw_s);
                                            if(raw_shi > 0.0) {
                                                sub_hi_w = raw_shi;
                                                sb_hi = sb_hi_map.lookup(tb, nsub_hi);
                                            }
                                        }
                                        if(add_sub_to_work) {
                                            w_tot += sub_norm * raw_s * domain_subcycle_freq_scale(tb, sub_ref_bin);
                                        }
                                    }
                                } else {
                                    const double sw_raw = domain_subcycle_work_core(p, pp, cp, sub_ref_bin);
                                    if(sw_raw > 0.0) {sub_w = sub_norm * sw_raw;}
                                }
                            }
#else
                            (void) sub_norm; (void) sub_ref_bin; (void) sub_hi_w; (void) sb_hi;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
                            if(d_work_cool && type == 0 && cool_norm > 0.0) {
                                const double raw_c = domain_cooling_raw_work_from_bucket(cp[p].CoolingEvalBucket);
                                if(raw_c > 0.0) {
                                    cool_w = raw_c;
                                    cb = cb_map.lookup(tb, ncool);
                                    if(add_cool_to_work) {
                                        w_tot += cool_norm * raw_c * domain_gas_freq_scale(tb, cool_ref_bin);
                                    }
                                }
                            }
#else
                            (void) cool_norm; (void) cool_ref_bin; (void) cool_w; (void) cb;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                            if(d_work_grav) {
                                gw_band = gw;
                                gb = gb_map.lookup(domain_work_bin_core((int) pp[p].MinGravWorkBin, tb), ngrav);
                                if(sw > 0.0) {
                                    sw_band = sw;
#if defined(GALSF) && !defined(CHIMES)
                                    sb_g = gb_map.lookup(domain_work_bin_core((int) pp[p].MinExtraWorkBin, tb), ngrav);
#else
                                    sb_g = gb_map.lookup(tb, ngrav);
#endif
                                }
                            }
#else
                            (void) gw_band; (void) sw_band; (void) gb; (void) sb_g;
#endif
                        }
                    }
                }
                s_leaf[r] = leaf;
                s_w[r]    = w_tot;
                s_wg[r]   = hw;
                s_ws[r]   = sub_multi ? 0.0 : sub_w;
                s_cnt[r]  = cnt;
                s_cgas[r] = cgas;
                if(r == 0) {s_unif[0] = 1;}
                team.team_barrier();
                const int leaf0 = s_leaf[0];
                if(leaf0 < 0 || (p < n && leaf != leaf0)) {s_unif[0] = 0;}
                team.team_barrier();

                if(s_unif[0] != 0) {
                    for(int s = TEAM / 2; s > 0; s >>= 1) {
                        if(r < s) {
                            s_w[r]    += s_w[r + s];
                            s_wg[r]   += s_wg[r + s];
                            s_ws[r]   += s_ws[r + s];
                            s_cnt[r]  += s_cnt[r + s];
                            s_cgas[r] += s_cgas[r + s];
                        }
                        team.team_barrier();
                    }
                    if(r == 0) {
                        if(s_cnt[0]  > 0)   {Kokkos::atomic_add(&d_count[leaf0],     s_cnt[0]);}
                        if(s_cgas[0] > 0)   {Kokkos::atomic_add(&d_count_gas[leaf0], s_cgas[0]);}
                        if(s_wg[0]   != 0.0){Kokkos::atomic_add(&d_work_gas[leaf0],  s_wg[0]);}
#if (DOMAIN_TIMEBINS != 1)
                        if(s_w[0]    != 0.0){Kokkos::atomic_add(&d_work[leaf0],      s_w[0]);}
#endif
                        if(d_work_sub && !sub_multi && s_ws[0] != 0.0) {Kokkos::atomic_add(&d_work_sub[leaf0], s_ws[0]);}
                    }
                    if(d_work_sub && sub_multi) {
                        for(int k = r; k < nsub; k += TEAM) {s_sub_b[k] = 0.0;}
                        team.team_barrier();
                        if(leaf >= 0 && sb >= 0 && sub_w > 0.0) {Kokkos::atomic_add(&s_sub_b[sb], sub_w);}
                        if(leaf >= 0 && nsub_hi > 0 && sb_hi >= 0 && sub_hi_w > 0.0) {Kokkos::atomic_add(&s_sub_b[nsub_tot + sb_hi], sub_hi_w);}
                        team.team_barrier();
                        for(int k = r; k < nsub; k += TEAM) {
                            if(s_sub_b[k] != 0.0) {Kokkos::atomic_add(&d_work_sub[(size_t) k * (size_t) ntl + (size_t) leaf0], s_sub_b[k]);}
                        }
                    }
                    if(d_work_cool) {
                        for(int k = r; k < ncool; k += TEAM) {s_cool_b[k] = 0.0;}
                        team.team_barrier();
                        if(leaf >= 0 && cb >= 0 && cool_w > 0.0) {Kokkos::atomic_add(&s_cool_b[cb], cool_w);}
                        team.team_barrier();
                        for(int k = r; k < ncool; k += TEAM) {
                            if(s_cool_b[k] != 0.0) {Kokkos::atomic_add(&d_work_cool[(size_t) k * (size_t) ntl + (size_t) leaf0], s_cool_b[k]);}
                        }
                    }
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                    if(d_work_grav) {
                        for(int k = r; k < ngrav; k += TEAM) {s_grav_b[k] = 0.0;}
                        team.team_barrier();
                        if(leaf >= 0) {
                            if(gb >= 0 && gw_band > 0.0) {Kokkos::atomic_add(&s_grav_b[gb], gw_band);}
                            if(sb_g >= 0 && sw_band > 0.0) {Kokkos::atomic_add(&s_grav_b[sb_g], sw_band);}
                        }
                        team.team_barrier();
                        for(int k = r; k < ngrav; k += TEAM) {
                            if(s_grav_b[k] != 0.0) {Kokkos::atomic_add(&d_work_grav[(size_t) k * (size_t) ntl + (size_t) leaf0], s_grav_b[k]);}
                        }
                    }
#endif
#if (DOMAIN_TIMEBINS == 1)
                    for(int k = r; k < ntb; k += TEAM) {s_bg[k] = 0.0; s_bh[k] = 0.0;}
                    team.team_barrier();
                    if(leaf >= 0) {
                        if(lg >= 0 && gw_b > 0.0) {Kokkos::atomic_add(&s_bg[lg], gw_b);}
                        if(ls >= 0 && sw_b > 0.0) {Kokkos::atomic_add(&s_bg[ls], sw_b);}
                        if(lh >= 0 && hw   != 0.0){Kokkos::atomic_add(&s_bh[lh], hw);}
                    }
                    team.team_barrier();
                    for(int k = r; k < ntb; k += TEAM) {
                        if(s_bg[k] != 0.0) {Kokkos::atomic_add(&d_bin_grav[(size_t) k * (size_t) ntl + (size_t) leaf0], s_bg[k]);}
                        if(s_bh[k] != 0.0) {Kokkos::atomic_add(&d_bin_hydro[(size_t) k * (size_t) ntl + (size_t) leaf0], s_bh[k]);}
                    }
#endif
                } else {
                    if(leaf >= 0 && (r == 0 || s_leaf[r - 1] != leaf)) {
                        double aw = 0.0, awg = 0.0, aws = 0.0;
                        int ac = 0, acg = 0;
                        for(int k = r; k < TEAM && s_leaf[k] == leaf; k++) {
                            aw  += s_w[k];
                            awg += s_wg[k];
                            aws += s_ws[k];
                            ac  += s_cnt[k];
                            acg += s_cgas[k];
                        }
                        if(ac  > 0)    {Kokkos::atomic_add(&d_count[leaf],     ac);}
                        if(acg > 0)    {Kokkos::atomic_add(&d_count_gas[leaf], acg);}
                        if(awg != 0.0) {Kokkos::atomic_add(&d_work_gas[leaf],  awg);}
#if (DOMAIN_TIMEBINS != 1)
                        if(aw  != 0.0) {Kokkos::atomic_add(&d_work[leaf],      aw);}
#endif
                        if(d_work_sub && !sub_multi && aws != 0.0) {Kokkos::atomic_add(&d_work_sub[leaf], aws);}
                    }
                    if(d_work_sub && sub_multi && leaf >= 0) {
                        if(sb >= 0 && sub_w > 0.0) {
                            Kokkos::atomic_add(&d_work_sub[(size_t) sb * (size_t) ntl + (size_t) leaf], sub_w);
                        }
                        if(nsub_hi > 0 && sb_hi >= 0 && sub_hi_w > 0.0) {
                            Kokkos::atomic_add(&d_work_sub[(size_t)(nsub_tot + sb_hi) * (size_t) ntl + (size_t) leaf], sub_hi_w);
                        }
                    }
                    if(d_work_cool && leaf >= 0 && cb >= 0 && cool_w > 0.0) {
                        Kokkos::atomic_add(&d_work_cool[(size_t) cb * (size_t) ntl + (size_t) leaf], cool_w);
                    }
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                    if(d_work_grav && leaf >= 0) {
                        if(gb >= 0 && gw_band > 0.0) {
                            Kokkos::atomic_add(&d_work_grav[(size_t) gb * (size_t) ntl + (size_t) leaf], gw_band);
                        }
                        if(sb_g >= 0 && sw_band > 0.0) {
                            Kokkos::atomic_add(&d_work_grav[(size_t) sb_g * (size_t) ntl + (size_t) leaf], sw_band);
                        }
                    }
#endif
#if (DOMAIN_TIMEBINS == 1)
                    if(leaf >= 0) {
                        if(lg >= 0 && gw_b > 0.0) {Kokkos::atomic_add(&d_bin_grav[(size_t) lg * (size_t) ntl + (size_t) leaf], gw_b);}
                        if(ls >= 0 && sw_b > 0.0) {Kokkos::atomic_add(&d_bin_grav[(size_t) ls * (size_t) ntl + (size_t) leaf], sw_b);}
                        if(lh >= 0 && hw   != 0.0){Kokkos::atomic_add(&d_bin_hydro[(size_t) lh * (size_t) ntl + (size_t) leaf], hw);}
                    }
#endif
                }
            });
#else
        Kokkos::parallel_for("gpu_domain_sumcost_leaves",
            Kokkos::RangePolicy<DdExec>(ex, 0, n),
            KOKKOS_LAMBDA(const int p) {
#ifdef SUBFIND
                if(grnr >= 0 && pp[p].GrNr != grnr) {d_pleaf[p] = -1; return;}
#else
                (void) grnr;
#endif
                const peanokey key = d_keys[p];
                int no = 0;
                peanokey mask = ((peanokey) 7) << (3 * (BITS_PER_DIMENSION - 1));
                int shift = 3 * (BITS_PER_DIMENSION - 1);
                while(tw[no].Daughter >= 0) {
                    no = tw[no].Daughter + (int)((key & mask) >> shift);
                    mask >>= 3;
                    shift -= 3;
                }
                const int leaf = tw[no].Leaf;
                d_pleaf[p] = leaf;
                if(leaf < 0 || leaf >= ntl) {return;}

                const int type = (int) pp[p].Type;
                const int tb   = (int) pp[p].TimeBin;
                const double gw = 0.1 + (double) pp[p].GravWork;
#if defined(GALSF) && !defined(CHIMES)
                const double sw = stellar_scale * (double) pp[p].ExtraWorkEstimate;
#else
                const double sw = 0.0;
                (void) stellar_scale;
#endif
                double hw = 0.0;
                if(type == 0) {
                    hw = (double) cp[p].HydroWorkEstimate;
                    if(prepay && tb >= 0 && tb < 64 && (((active_mask >> tb) & 1ULL) != 0ULL)) {
                        hw += domain_gas_work_weight_core(p, pp, cp);
                    }
                    Kokkos::atomic_add(&d_work_gas[leaf], hw);
                    Kokkos::atomic_inc(&d_count_gas[leaf]);
                }
                Kokkos::atomic_inc(&d_count[leaf]);
#if (DOMAIN_TIMEBINS == 1)
                (void) inv_grav; (void) inv_hydro;
                const int lg = lk.lookup(dd_work_bin(pp[p].MinGravWorkBin, tb), ntb);
                if(lg >= 0 && gw > 0.0) {Kokkos::atomic_add(&d_bin_grav[(size_t) lg * (size_t) ntl + (size_t) leaf], gw);}
                if(sw > 0.0) {
#if defined(GALSF) && !defined(CHIMES)
                    const int ls = lk.lookup(dd_work_bin(pp[p].MinExtraWorkBin, tb), ntb);
#else
                    const int ls = lk.lookup(tb, ntb);
#endif
                    if(ls >= 0) {Kokkos::atomic_add(&d_bin_grav[(size_t) ls * (size_t) ntl + (size_t) leaf], sw);}
                }
                if(type == 0) {
                    const int lh = lk.lookup(dd_work_bin(cp[p].MinHydroWorkBin, tb), ntb);
                    if(lh >= 0) {Kokkos::atomic_add(&d_bin_hydro[(size_t) lh * (size_t) ntl + (size_t) leaf], hw);}
                }
#else
                double total = (gw + sw) * inv_grav + hw * inv_hydro;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                if(d_work_sub && type == 0 && sub_norm > 0.0) {
                    if(sub_multi) {
                        const double base_s = domain_subcycle_base_raw_work_core(p, pp, cp);
                        if(base_s > 0.0) {
                            const double raw_s = domain_subcycle_raw_work_from_base(p, pp, cp, base_s);
                            const int sb = sb_map.lookup(tb, nsub_tot);
                            if(sb >= 0) {Kokkos::atomic_add(&d_work_sub[(size_t) sb * (size_t) ntl + (size_t) leaf], raw_s);}
                            if(nsub_hi > 0) {
                                const double raw_shi = domain_subcycle_hifreq_raw_work_from_base(base_s, raw_s);
                                if(raw_shi > 0.0) {
                                    const int sb_hi = sb_hi_map.lookup(tb, nsub_hi);
                                    if(sb_hi >= 0) {Kokkos::atomic_add(&d_work_sub[(size_t)(nsub_tot + sb_hi) * (size_t) ntl + (size_t) leaf], raw_shi);}
                                }
                            }
#if (DOMAIN_TIMEBINS != 1)
                            if(add_sub_to_work) {total += sub_norm * raw_s * domain_subcycle_freq_scale(tb, sub_ref_bin);}
#endif
                        }
                    } else {
                        const double sw_raw = domain_subcycle_work_core(p, pp, cp, sub_ref_bin);
                        if(sw_raw > 0.0) {
                            const double sub_w = sub_norm * sw_raw;
                            if(sub_w > 0.0) {Kokkos::atomic_add(&d_work_sub[leaf], sub_w);}
                        }
                    }
                }
#else
                (void) sub_norm; (void) sub_ref_bin;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
                if(d_work_cool && type == 0 && cool_norm > 0.0) {
                    const double raw_c = domain_cooling_raw_work_from_bucket(cp[p].CoolingEvalBucket);
                    if(raw_c > 0.0) {
                        const int cb = cb_map.lookup(tb, ncool);
                        if(cb >= 0) {Kokkos::atomic_add(&d_work_cool[(size_t) cb * (size_t) ntl + (size_t) leaf], raw_c);}
                        if(add_cool_to_work) {total += cool_norm * raw_c * domain_gas_freq_scale(tb, cool_ref_bin);}
                    }
                }
#else
                (void) cool_norm; (void) cool_ref_bin;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                if(d_work_grav) {
                    const int gb = gb_map.lookup(domain_work_bin_core((int) pp[p].MinGravWorkBin, tb), ngrav);
                    if(gb >= 0 && gw > 0.0) {Kokkos::atomic_add(&d_work_grav[(size_t) gb * (size_t) ntl + (size_t) leaf], gw);}
                    if(sw > 0.0) {
#if defined(GALSF) && !defined(CHIMES)
                        const int sb_g = gb_map.lookup(domain_work_bin_core((int) pp[p].MinExtraWorkBin, tb), ngrav);
#else
                        const int sb_g = gb_map.lookup(tb, ngrav);
#endif
                        if(sb_g >= 0) {Kokkos::atomic_add(&d_work_grav[(size_t) sb_g * (size_t) ntl + (size_t) leaf], sw);}
                    }
                }
#endif
#if (DOMAIN_TIMEBINS != 1)
                Kokkos::atomic_add(&d_work[leaf], total);
#endif
            });
#endif
        if(defer_fence) {
            if(gizmo_gpu_check_launch_error("gpu_domain_sumcost_leaves_device", n) != 0) {
                dd_recover();
                return 0;
            }
            g_hist_fence_pending = true;
        } else {
            ex.fence("gpu_domain_sumcost_leaves_device");
        }
    } catch(...) {
        dd_recover();
        return 0;
    }
    if(!defer_fence && gizmo_gpu_check_last_error("gpu_domain_sumcost_leaves_device", n) != 0) {return 0;}
    (void) d_flt;
    g_walk_n = n;
    g_hist_state.valid = true;
    g_hist_state.n = n;
    g_hist_state.ntl = ntl;
    g_hist_state.nsub = nsub;
    g_hist_state.nsub_tot = nsub_tot;
    g_hist_state.ncool = ncool;
    g_hist_state.ngrav = ngrav;
    g_hist_state.ntb = ntb;
    g_hist_state.prepay = prepay;
    g_hist_state.grnr = grnr;
    g_hist_state.active_timebin_mask = active_mask;
    g_hist_state.inv_grav_total = inv_grav;
    g_hist_state.inv_hydro_total = inv_hydro;
    g_hist_state.stellar_prior_scale = stellar_scale;
    g_hist_state.subcycle_norm_factor = sub_norm;
    g_hist_state.subcycle_ref_bin = sub_ref_bin;
    g_hist_state.add_subcycle_to_work = add_sub_to_work;
    g_hist_state.cooling_norm_factor = cool_norm;
    g_hist_state.cooling_ref_bin = cool_ref_bin;
    g_hist_state.add_cooling_to_work = add_cool_to_work;
    memcpy(g_hist_state.sub_map,    sb_map.map,    sizeof(g_hist_state.sub_map));
    memcpy(g_hist_state.sub_hi_map, sb_hi_map.map, sizeof(g_hist_state.sub_hi_map));
    memcpy(g_hist_state.cool_map,   cb_map.map,    sizeof(g_hist_state.cool_map));
    memcpy(g_hist_state.grav_map,   gb_map.map,    sizeof(g_hist_state.grav_map));
#if (DOMAIN_TIMEBINS == 1)
    memcpy(g_hist_state.last_k, lk.map, sizeof(g_hist_state.last_k));
#else
    memset(g_hist_state.last_k, 0, sizeof(g_hist_state.last_k));
#endif
    g_hist_state.n_dbl_slots = n_dbl_slots;
    g_hist_state.flt_off = flt_off;
    g_hist_state.cnt_off = cnt_off;
    return 1;
}

int gpu_domain_sumcost_reduce_to_segments(int n_topleaves, int n_segments,
                                          const int *seg_start, const int *seg_end,
                                          int n_sub_bands, int n_cool_bands, int n_grav_bands,
                                          double *seg_out)
{
    auto drain_pending_hist = [&]() {
        if(g_hist_fence_pending) {
            g_hist_fence_pending = false;
            try {Kokkos::DefaultExecutionSpace().fence("gpu_domain_sumcost_leaves_drain");}
            catch(...) {dd_recover();}
        }
    };
    if(!g_hist_state.valid || !g_hist.p || n_topleaves <= 0 || n_segments <= 0 || !seg_start || !seg_end || !seg_out) {drain_pending_hist(); return 0;}
    if(g_hist_state.ntl != n_topleaves || g_hist_state.nsub != n_sub_bands ||
       g_hist_state.ncool != n_cool_bands || g_hist_state.ngrav != n_grav_bands || g_hist_state.ntb != 0) {drain_pending_hist(); return 0;}
    constexpr int MAX_SEG_Q = 4 + DOMAIN_MAX_SUBCYCLE_BANDS + DOMAIN_MAX_COOLING_BANDS + DOMAIN_MAX_GRAV_BANDS;
    const int n_q = 4 + n_sub_bands + n_cool_bands + n_grav_bands;
    if(n_q > MAX_SEG_Q) {drain_pending_hist(); return 0;}
    for(int s = 0; s < n_segments; s++) {
        if(seg_start[s] < 0 || seg_end[s] < seg_start[s] || seg_end[s] >= n_topleaves) {drain_pending_hist(); return 0;}
    }

    const size_t bounds_elems = 2 * (size_t) n_segments;
    const size_t bounds_bytes = bounds_elems * sizeof(int);
    const size_t out_elems = (size_t) n_segments * (size_t) n_q;
    const size_t out_bytes = out_elems * sizeof(double);
    double *d_seg_out = static_cast<double *>(dd_buf_reserve(g_small, out_bytes, "gpu_domain_small"));
    if(!d_seg_out) {drain_pending_hist(); return 0;}

    /* Host-shadow verified device cache for DomainStartList/DomainEndList: O(n_segments) memcmp
     * avoids per-call H2D copy and staging fence on every zero-churn / unchanged-segment call. */
    const bool shadow_hit = (g_seg_bounds.p != nullptr && g_seg_bounds.cap >= bounds_bytes
                             && g_seg_bounds_shadow.size() == bounds_elems
                             && memcmp(g_seg_bounds_shadow.data(), seg_start, (size_t) n_segments * sizeof(int)) == 0
                             && memcmp(g_seg_bounds_shadow.data() + n_segments, seg_end, (size_t) n_segments * sizeof(int)) == 0);
    int *d_bounds = nullptr;
    if(shadow_hit) {
        d_bounds = static_cast<int *>(g_seg_bounds.p);
    } else {
        d_bounds = static_cast<int *>(dd_buf_reserve(g_seg_bounds, bounds_bytes, "gpu_domain_seg_bounds"));
        if(!d_bounds) {g_seg_bounds_shadow.clear(); drain_pending_hist(); return 0;}
        try {g_seg_bounds_shadow.resize(bounds_elems);}
        catch(const std::bad_alloc &) {g_seg_bounds_shadow.clear(); drain_pending_hist(); return 0;}
        memcpy(g_seg_bounds_shadow.data(),              seg_start, (size_t) n_segments * sizeof(int));
        memcpy(g_seg_bounds_shadow.data() + n_segments, seg_end,   (size_t) n_segments * sizeof(int));
        if(!gizmo_gpu_copy_to_device_staged(d_bounds, g_seg_bounds_shadow.data(), bounds_bytes)) {
            g_seg_bounds_shadow.clear();
            drain_pending_hist();
            return 0;
        }
        g_hist_fence_pending = false;
    }

    const char *d_hist_raw = static_cast<const char *>(g_hist.p);
    const double *d_dbl = reinterpret_cast<const double *>(d_hist_raw);
    const int    *d_cnt = reinterpret_cast<const int *>(d_hist_raw + g_hist_state.cnt_off);
    const double *d_work      = d_dbl;
    const double *d_work_gas  = d_work + n_topleaves;
    const double *d_work_sub  = (n_sub_bands > 0) ? (d_work_gas + n_topleaves) : nullptr;
    const double *d_work_cool = (n_cool_bands > 0) ? (d_work_gas + n_topleaves + (size_t) n_sub_bands * (size_t) n_topleaves) : nullptr;
    const double *d_work_grav = (n_grav_bands > 0) ? (d_work_gas + n_topleaves + (size_t)(n_sub_bands + n_cool_bands) * (size_t) n_topleaves) : nullptr;
    const int    *d_count     = d_cnt;
    const int    *d_count_gas = d_cnt + n_topleaves;

    char *pin_seg = dd_pin_small_reserve(out_bytes);
    bool pin_seg_copied = false;
    try {
        Kokkos::DefaultExecutionSpace ex;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
        using SegTeamPolicy = Kokkos::TeamPolicy<DdExec>;
        using SegScratchDbl = Kokkos::View<double *, typename DdExec::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        constexpr int SEG_TEAM = 64;
        SegTeamPolicy policy(ex, n_segments, SEG_TEAM);
        policy.set_scratch_size(0, Kokkos::PerTeam(SegScratchDbl::shmem_size(n_q * SEG_TEAM)));
        Kokkos::parallel_for("gpu_domain_reduce_leaves_to_segments", policy,
            KOKKOS_LAMBDA(const SegTeamPolicy::member_type &team) {
                SegScratchDbl s_red(team.team_scratch(0), n_q * SEG_TEAM);
                const int s = team.league_rank();
                const int r = team.team_rank();
                const int lo = d_bounds[s];
                const int hi = d_bounds[n_segments + s];
                double acc[MAX_SEG_Q];
                for(int q = 0; q < n_q; q++) {acc[q] = 0.0;}
                for(int leaf = lo + r; leaf <= hi; leaf += SEG_TEAM) {
                    acc[0] += d_work[leaf];
                    acc[1] += (double) d_count[leaf];
                    acc[2] += d_work_gas[leaf];
                    acc[3] += (double) d_count_gas[leaf];
                    for(int b = 0; b < n_sub_bands; b++) {
                        acc[4 + b] += d_work_sub[(size_t) b * (size_t) n_topleaves + (size_t) leaf];
                    }
                    for(int b = 0; b < n_cool_bands; b++) {
                        acc[4 + n_sub_bands + b] += d_work_cool[(size_t) b * (size_t) n_topleaves + (size_t) leaf];
                    }
                    for(int b = 0; b < n_grav_bands; b++) {
                        acc[4 + n_sub_bands + n_cool_bands + b] += d_work_grav[(size_t) b * (size_t) n_topleaves + (size_t) leaf];
                    }
                }
                for(int q = 0; q < n_q; q++) {s_red(q * SEG_TEAM + r) = acc[q];}
                team.team_barrier();
                for(int stride = SEG_TEAM / 2; stride > 0; stride >>= 1) {
                    if(r < stride) {
                        for(int q = 0; q < n_q; q++) {
                            s_red(q * SEG_TEAM + r) += s_red(q * SEG_TEAM + r + stride);
                        }
                    }
                    team.team_barrier();
                }
                if(r == 0) {
                    double *dst = d_seg_out + (size_t) s * (size_t) n_q;
                    for(int q = 0; q < n_q; q++) {dst[q] = s_red(q * SEG_TEAM);}
                }
            });
#else
        Kokkos::parallel_for("gpu_domain_reduce_leaves_to_segments",
            Kokkos::RangePolicy<DdExec>(ex, 0, n_segments),
            KOKKOS_LAMBDA(const int s) {
                const int lo = d_bounds[s];
                const int hi = d_bounds[n_segments + s];
                double *dst = d_seg_out + (size_t) s * (size_t) n_q;
                for(int q = 0; q < n_q; q++) {dst[q] = 0.0;}
                for(int leaf = lo; leaf <= hi; leaf++) {
                    dst[0] += d_work[leaf];
                    dst[1] += (double) d_count[leaf];
                    dst[2] += d_work_gas[leaf];
                    dst[3] += (double) d_count_gas[leaf];
                    for(int b = 0; b < n_sub_bands; b++) {
                        dst[4 + b] += d_work_sub[(size_t) b * (size_t) n_topleaves + (size_t) leaf];
                    }
                    for(int b = 0; b < n_cool_bands; b++) {
                        dst[4 + n_sub_bands + b] += d_work_cool[(size_t) b * (size_t) n_topleaves + (size_t) leaf];
                    }
                    for(int b = 0; b < n_grav_bands; b++) {
                        dst[4 + n_sub_bands + n_cool_bands + b] += d_work_grav[(size_t) b * (size_t) n_topleaves + (size_t) leaf];
                    }
                }
            });
#endif
        if(pin_seg) {
            using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
            Kokkos::deep_copy(ex,
                Kokkos::View<double *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(reinterpret_cast<double *>(pin_seg), out_elems),
                Kokkos::View<const double *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(d_seg_out, out_elems));
            pin_seg_copied = true;
        }
        ex.fence("gpu_domain_reduce_leaves_to_segments");
        g_hist_fence_pending = false;
    } catch(...) {
        g_hist_fence_pending = false;
        dd_recover();
        return 0;
    }
    if(gizmo_gpu_check_last_error("gpu_domain_reduce_leaves_to_segments", n_segments) != 0) {return 0;}
    if(pin_seg_copied) {
        memcpy(seg_out, g_pin_small_d2h, out_bytes);
        return 1;
    }
    return gizmo_gpu_copy_from_device_staged(seg_out, d_seg_out, out_bytes) ? 1 : 0;
}

int gpu_domain_sumcost_leaves_copy_d2h(const struct GpuDomainSumCostParams *params,
                                       float *local_work_out, float *local_work_gas_out,
                                       float *local_work_sub_out, float *local_work_cool_out,
                                       float *local_work_grav_out,
                                       int *local_count_out, int *local_count_gas_out,
                                       float *bin_grav_out, float *bin_hydro_out)
{
    if(g_hist_fence_pending) {
        g_hist_fence_pending = false;
        try {Kokkos::DefaultExecutionSpace().fence("gpu_domain_sumcost_leaves_copy_drain");}
        catch(...) {dd_recover(); return 0;}
    }
    if(!g_hist_state.valid || !g_hist.p || !params) {return 0;}
    if(!local_work_out || !local_work_gas_out || !local_count_out || !local_count_gas_out) {return 0;}
    const int ntl = params->n_topleaves;
    const int nsub = (local_work_sub_out != nullptr && params->n_sub_bands > 0)
        ? std::min(DOMAIN_MAX_SUBCYCLE_BANDS, params->n_sub_bands) : 0;
    const int ncool = (local_work_cool_out != nullptr && params->n_cool_bands > 0)
        ? std::min(DOMAIN_MAX_COOLING_BANDS, params->n_cool_bands) : 0;
    const int ngrav = (local_work_grav_out != nullptr && params->n_grav_bands > 0)
        ? std::min(DOMAIN_MAX_GRAV_BANDS, params->n_grav_bands) : 0;
#if (DOMAIN_TIMEBINS == 1)
    const int ntb = params->ntb;
    if(!bin_grav_out || !bin_hydro_out) {return 0;}
#else
    const int ntb = 0;
    (void) bin_grav_out; (void) bin_hydro_out;
#endif
    const int nsub_tot = (nsub > 1)
        ? ((params->n_sub_total_bands > 0 && params->n_sub_total_bands <= nsub) ? params->n_sub_total_bands : nsub)
        : nsub;
    const int nsub_hi = (nsub > 1) ? (nsub - nsub_tot) : 0;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    const int add_sub_req = params->add_subcycle_to_work;
#else
    const int add_sub_req = 0;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    const int add_cool_req = params->add_cooling_to_work;
#else
    const int add_cool_req = 0;
#endif
    if(g_hist_state.n != params->n || g_hist_state.ntl != ntl || g_hist_state.nsub != nsub ||
       g_hist_state.nsub_tot != nsub_tot || g_hist_state.ncool != ncool || g_hist_state.ngrav != ngrav || g_hist_state.ntb != ntb ||
       g_hist_state.prepay != params->prepay || g_hist_state.grnr != params->grnr ||
       g_hist_state.active_timebin_mask != params->active_timebin_mask ||
       g_hist_state.inv_grav_total != params->inv_grav_total ||
       g_hist_state.inv_hydro_total != params->inv_hydro_total ||
       g_hist_state.stellar_prior_scale != params->stellar_prior_scale ||
       g_hist_state.subcycle_norm_factor != params->subcycle_norm_factor ||
       g_hist_state.subcycle_ref_bin != params->subcycle_ref_bin ||
       g_hist_state.add_subcycle_to_work != add_sub_req ||
       g_hist_state.cooling_norm_factor != params->cooling_norm_factor ||
       g_hist_state.cooling_ref_bin != params->cooling_ref_bin ||
       g_hist_state.add_cooling_to_work != add_cool_req) {return 0;}
    if(nsub > 1) {
        if(!params->sub_band_for_bin || memcmp(g_hist_state.sub_map, params->sub_band_for_bin, TIMEBINS) != 0) {return 0;}
        if(nsub_hi > 0 && (!params->sub_hi_band_for_bin || memcmp(g_hist_state.sub_hi_map, params->sub_hi_band_for_bin, TIMEBINS) != 0)) {return 0;}
    }
    if(ncool > 0) {
        if(!params->cool_band_for_bin || memcmp(g_hist_state.cool_map, params->cool_band_for_bin, TIMEBINS) != 0) {return 0;}
    }
    if(ngrav > 0) {
        if(!params->grav_band_for_bin || memcmp(g_hist_state.grav_map, params->grav_band_for_bin, TIMEBINS) != 0) {return 0;}
    }
#if (DOMAIN_TIMEBINS == 1)
    if(!params->last_k_for_bin) {return 0;}
    for(int b = 0; b < TIMEBINS; b++) {
        if(g_hist_state.last_k[b] != (signed char) params->last_k_for_bin[b]) {return 0;}
    }
#endif

    char *d_hist_raw = static_cast<char *>(g_hist.p);
    const double *d_dbl = reinterpret_cast<const double *>(d_hist_raw);
    float        *d_flt = reinterpret_cast<float  *>(d_hist_raw + g_hist_state.flt_off);
    const int    *d_cnt = reinterpret_cast<const int *>(d_hist_raw + g_hist_state.cnt_off);
    const size_t n_dbl_slots = g_hist_state.n_dbl_slots;
    const size_t flt_bytes = n_dbl_slots * sizeof(float);
    const size_t cnt_bytes = 2 * (size_t) ntl * sizeof(int);

    try {
        Kokkos::DefaultExecutionSpace ex;
        Kokkos::parallel_for("gpu_domain_sumcost_narrow",
            DdIdx64(ex, 0, (int64_t) n_dbl_slots),
            KOKKOS_LAMBDA(const int64_t idx) {
                d_flt[idx] = (float) d_dbl[idx];
            });
        ex.fence("gpu_domain_sumcost_narrow");
    } catch(...) {
        dd_recover();
        return 0;
    }
    if(gizmo_gpu_check_last_error("gpu_domain_sumcost_narrow", (int) std::min(n_dbl_slots, (size_t) INT_MAX)) != 0) {return 0;}

    std::vector<float> h_flt;
    std::vector<int>   h_cnt;
    try {
        h_flt.resize(n_dbl_slots);
        h_cnt.resize(2 * (size_t) ntl);
    } catch(const std::bad_alloc &) {return 0;}
    if(!gizmo_gpu_copy_from_device_staged(h_flt.data(), d_flt, flt_bytes) ||
       !gizmo_gpu_copy_from_device_staged(h_cnt.data(), d_cnt, cnt_bytes)) {return 0;}

    memcpy(local_work_out,     h_flt.data(),       (size_t) ntl * sizeof(float));
    memcpy(local_work_gas_out, h_flt.data() + ntl, (size_t) ntl * sizeof(float));
    size_t flt_cur = 2 * (size_t) ntl;
    if(nsub > 0) {
        const size_t sub_elems = (size_t) nsub * (size_t) ntl;
        memcpy(local_work_sub_out, h_flt.data() + flt_cur, sub_elems * sizeof(float));
        flt_cur += sub_elems;
    }
    if(ncool > 0) {
        const size_t cool_elems = (size_t) ncool * (size_t) ntl;
        memcpy(local_work_cool_out, h_flt.data() + flt_cur, cool_elems * sizeof(float));
        flt_cur += cool_elems;
    }
    if(ngrav > 0) {
        const size_t grav_elems = (size_t) ngrav * (size_t) ntl;
        memcpy(local_work_grav_out, h_flt.data() + flt_cur, grav_elems * sizeof(float));
        flt_cur += grav_elems;
    }
#if (DOMAIN_TIMEBINS == 1)
    const size_t bin_elems = (size_t) ntb * (size_t) ntl;
    memcpy(bin_grav_out,  h_flt.data() + flt_cur,             bin_elems * sizeof(float));
    memcpy(bin_hydro_out, h_flt.data() + flt_cur + bin_elems, bin_elems * sizeof(float));
#endif
    memcpy(local_count_out,     h_cnt.data(),       (size_t) ntl * sizeof(int));
    memcpy(local_count_gas_out, h_cnt.data() + ntl, (size_t) ntl * sizeof(int));
    return 1;
}

int gpu_domain_sumcost_leaves(const struct GpuDomainSumCostParams *params,
                              float *local_work_out, float *local_work_gas_out,
                              float *local_work_sub_out, float *local_work_cool_out,
                              float *local_work_grav_out,
                              int *local_count_out, int *local_count_gas_out,
                              float *bin_grav_out, float *bin_hydro_out)
{
    if(!params || !local_work_out || !local_work_gas_out || !local_count_out || !local_count_gas_out) {return 0;}
    struct GpuDomainSumCostParams sp = *params;
    if(!local_work_sub_out)  {sp.n_sub_bands = 0; sp.n_sub_total_bands = 0; sp.sub_band_for_bin = nullptr; sp.sub_hi_band_for_bin = nullptr;}
    if(!local_work_cool_out) {sp.n_cool_bands = 0; sp.cool_band_for_bin = nullptr;}
    if(!local_work_grav_out) {sp.n_grav_bands = 0; sp.grav_band_for_bin = nullptr;}
    if(!gpu_domain_sumcost_leaves_device(&sp)) {return 0;}
    return gpu_domain_sumcost_leaves_copy_d2h(&sp, local_work_out, local_work_gas_out,
                                              local_work_sub_out, local_work_cool_out,
                                              local_work_grav_out,
                                              local_count_out, local_count_gas_out,
                                              bin_grav_out, bin_hydro_out);
}

int gpu_domain_extent_outgrown(int n, int *outgrown_out)
{
    if(!outgrown_out || !gpu_domain_takes(n)) {return 0;}
    const struct particle_data *pp = P;
    const double c0 = DomainCorner[0], c1 = DomainCorner[1], c2 = DomainCorner[2], len = DomainLen;
    int any = 0;
    if(!dd_reduce("gpu_domain_extent_outgrown", n, KOKKOS_LAMBDA(const int i, int &acc) {
        if(position_outside_domain_extent(pp[i].Pos[0], pp[i].Pos[1], pp[i].Pos[2], c0, c1, c2, len)) {acc |= 1;}
    }, Kokkos::BOr<int>(any))) {return 0;}
    *outgrown_out = any;
    return 1;
}


int gpu_domain_local_extent(int n, int grnr, double xmin_out[3], double xmax_out[3])
{
    if(!gpu_domain_takes(n)) {return 0;}
    DdExtent f; f.pp = P; f.grnr = grnr;
    double v[6];
    try {
        Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> rv(v, 6);
        Kokkos::parallel_reduce("gpu_domain_local_extent", Kokkos::RangePolicy<DdExec>(0, n), f, rv);
        Kokkos::fence("gpu_domain_local_extent");
    }
    catch(...) {dd_recover(); return 0;}
    if(gizmo_gpu_check_last_error("gpu_domain_local_extent", n)) {return 0;}
    for(int k = 0; k < 3; k++) {xmin_out[k] = v[k]; xmax_out[k] = -v[3 + k];}
    return 1;
}


int gpu_domain_first_bad_type(int n, int *first_bad_out)
{
    if(!first_bad_out || !gpu_domain_takes(n)) {return 0;}
    const struct particle_data *pp = P;
    int first = n;
    if(!dd_reduce("gpu_domain_first_bad_type", n, KOKKOS_LAMBDA(const int i, int &acc) {
        if((pp[i].Type > 5 || pp[i].Type < 0) && i < acc) {acc = i;}
    }, Kokkos::Min<int>(first))) {return 0;}
    *first_bad_out = (first < n) ? first : n;
    return 1;
}


int gpu_domain_particle_records(struct domain_particle_record *rec_out, int n, int grnr)
{
    if(!rec_out || !gpu_domain_takes(n)) {return 0;}
    struct domain_particle_record *rec = (struct domain_particle_record *)
        dd_buf_reserve(g_bulk, (size_t) n * sizeof(struct domain_particle_record), "gpu_domain_bulk");
    if(!rec) {return 0;}
    try {GIZMO_GPU_ENSURE_ALL_FRESH();} catch(...) {dd_recover(); return 0;}   /* the gas weight reads All.DesNumNgb and the unit/timestep fields */
    struct particle_data *pp = P;
    struct gas_cell_data *cp = CellP;
    if(!dd_for("gpu_domain_particle_records", Kokkos::RangePolicy<DdExec>(0, n), KOKKOS_LAMBDA(const int i) {
        domain_particle_record_fill(&rec[i], i, pp, cp, grnr);
    }, n)) {return 0;}
    return gizmo_gpu_copy_from_device_staged(rec_out, rec, (size_t) n * sizeof(struct domain_particle_record)) ? 1 : 0;
}


int gpu_domain_dest_from_leaves(const int *owners, int nleaves, int n)
{
    gpu_domain_dest_invalidate();
    if(g_walk_n != n || !owners || nleaves <= 0 || !gpu_domain_takes(n)) {return 0;}
    const size_t bytes = (size_t) nleaves * sizeof(int);
    // Reuse exchange scratch, and bound its growth even for very large top trees.
    const size_t ranks = (size_t) std::max(1, GizmoRanksPerGpu);
    const size_t dest_bytes = (size_t) n * sizeof(int);
    const size_t growth = (g_small.cap < bytes ? std::max((size_t) 64 << 10, dd_cache_rounded_bytes(bytes)) : 0)
                        + (g_dest.cap < dest_bytes ? std::max((size_t) 64 << 10, dd_cache_rounded_bytes(dest_bytes)) : 0);
    if(std::max((size_t) 64 << 10, dd_cache_rounded_bytes(bytes)) > (16ULL << 20) / ranks ||
       (growth && !gizmo_gpu_let_hbm_fits(growth))) {return 0;}
    auto *d_owners = static_cast<int *>(dd_buf_reserve(g_small, bytes, "gpu_domain_small"));
    auto *dest = static_cast<int *>(dd_buf_reserve(g_dest, dest_bytes, "gpu_domain_dest"));
    if(!d_owners || !dest || !gizmo_gpu_copy_to_device_staged(d_owners, owners, bytes)) {return 0;}
    const auto *leaf = static_cast<const int *>(g_bulk.p);
    if(!dd_for("gpu_domain_dest_from_leaves", Kokkos::RangePolicy<DdExec>(0, n),
               KOKKOS_LAMBDA(const int i) {
                   const int l = leaf[i];
                   dest[i] = (l >= 0 && l < nleaves) ? d_owners[l] : -1;
               }, n)) {return 0;}
    g_dest_n = n;
    return 1;
}

int gpu_domain_set_dest(const int *dest, int n)
{
    g_dest_n = -1;
    g_order_n = g_order_m = -1;
    if(!dest || !gpu_domain_takes(n)) {return 0;}
    int *d = (int *) dd_buf_reserve(g_dest, (size_t) n * sizeof(int), "gpu_domain_dest");
    if(!d || !gizmo_gpu_copy_to_device_staged(d, dest, (size_t) n * sizeof(int))) {return 0;}
    g_dest_n = n;
    return 1;
}

void gpu_domain_dest_invalidate(void) {g_dest_n = -1; g_order_n = g_order_m = -1;}


int gpu_domain_flag_exports(int n, int this_task, int grnr, uint64_t p_bytes, uint64_t g_bytes, uint64_t *bytes_out)
{
    if(!bytes_out || g_dest_n != n || !gpu_domain_takes(n)) {return 0;}
    struct particle_data *pp = P;
    const int *dest = (const int *) g_dest.p;
    uint64_t bytes = 0;
    if(!dd_reduce("gpu_domain_flag_exports", n, KOKKOS_LAMBDA(const int k, uint64_t &acc) {
#ifdef SUBFIND
        if(grnr >= 0 && pp[k].GrNr != grnr) {return;}
#endif
        const int d = dest[k];
        if(d >= 0 && d != this_task) {
            pp[k].Type |= 32;
            acc += p_bytes + (((pp[k].Type & 15) == 0) ? g_bytes : (uint64_t) 0);
        }
    }, Kokkos::Sum<uint64_t>(bytes))) {
        /* A failed launch may have flagged some particles: the host pass that follows sets the same flags
           on the same particles (|= is idempotent), so whatever landed is consistent with it. */
        return 0;
    }
    (void) grnr;
    *bytes_out = bytes;
    return 1;
}


int gpu_domain_count_togo(int n, int this_task, int ntask, int grnr, int *togo, int *togo_gas)
{
    if(!togo || !togo_gas || ntask <= 0 || ntask > INT_MAX / 2 || g_dest_n != n || !gpu_domain_takes(n)) {return 0;}
    int *cnt = (int *) dd_buf_reserve(g_small, 2 * (size_t) ntask * sizeof(int), "gpu_domain_small");
    if(!cnt) {return 0;}
    struct particle_data *pp = P;
    const int *dest = (const int *) g_dest.p;
    const DdExec exec;
    if(!dd_for_async("gpu_domain_togo_zero", Kokkos::RangePolicy<DdExec>(exec, 0, 2 * ntask),
                     KOKKOS_LAMBDA(const int t) {cnt[t] = 0;})) {return 0;}
    if(!dd_for("gpu_domain_count_togo", Kokkos::RangePolicy<DdExec>(exec, 0, n), KOKKOS_LAMBDA(const int k) {
#ifdef SUBFIND
        if(grnr >= 0 && pp[k].GrNr != grnr) {return;}
#endif
        if(pp[k].Type & 32) {
            const int d = dest[k];
            if(d >= 0 && d != this_task) {
                Kokkos::atomic_add(&cnt[d], 1);
                if((pp[k].Type & 15) == 0) {Kokkos::atomic_add(&cnt[ntask + d], 1);}
                pp[k].Type |= 16;    /* flag this particle for export */
            }
        }
    }, n)) {
        /* As for the flags above: a partial |= 16 is the subset of what the host pass sets. */
        return 0;
    }
    (void) grnr;
    std::vector<int> h;
    try { h.resize((size_t) 2 * ntask); }
    catch(const std::bad_alloc &) { return 0; }
    if(!gizmo_gpu_copy_from_device_staged(h.data(), cnt, 2 * (size_t) ntask * sizeof(int))) {return 0;}
    for(int t = 0; t < ntask; t++) {togo[t] = h[(size_t) t]; togo_gas[t] = h[(size_t) ntask + t];}
    return 1;
}

int gpu_domain_dest_flag_and_count_togo(const int *owners, int nleaves, int n, int this_task, int ntask,
                                        int grnr, uint64_t p_bytes, uint64_t g_bytes,
                                        uint64_t max_bytes_for_bit16, uint64_t *bytes_out,
                                        int *togo, int *togo_gas)
{
    gpu_domain_dest_invalidate();
    if(!owners || !bytes_out || !togo || !togo_gas || nleaves <= 0 || ntask <= 0 || ntask > INT_MAX / 2
       || g_walk_n != n || !gpu_domain_takes(n)) {return 0;}
    const size_t cnt_bytes    = 2 * (size_t) ntask * sizeof(int);
    const size_t owners_off   = (cnt_bytes + 255ULL) & ~255ULL;
    const size_t owners_bytes = (size_t) nleaves * sizeof(int);
    const size_t small_bytes  = owners_off + owners_bytes;
    const size_t dest_bytes   = (size_t) n * sizeof(int);
    const size_t ranks        = (size_t) std::max(1, GizmoRanksPerGpu);
    const size_t growth = (g_small.cap < small_bytes ? std::max((size_t) 64 << 10, dd_cache_rounded_bytes(small_bytes)) : 0)
                        + (g_dest.cap < dest_bytes ? std::max((size_t) 64 << 10, dd_cache_rounded_bytes(dest_bytes)) : 0);
    if(std::max((size_t) 64 << 10, dd_cache_rounded_bytes(small_bytes)) > (16ULL << 20) / ranks ||
       (growth && !gizmo_gpu_let_hbm_fits(growth))) {return 0;}
    char *small_raw = static_cast<char *>(dd_buf_reserve(g_small, small_bytes, "gpu_domain_small"));
    int  *dest      = static_cast<int *>(dd_buf_reserve(g_dest, dest_bytes, "gpu_domain_dest"));
    if(!small_raw || !dest) {return 0;}
    int *cnt      = reinterpret_cast<int *>(small_raw);
    int *d_owners = reinterpret_cast<int *>(small_raw + owners_off);
    if(!gizmo_gpu_copy_to_device_staged(d_owners, owners, owners_bytes)) {return 0;}
    char *pin_cnt = dd_pin_small_reserve(cnt_bytes);
    const auto *leaf = static_cast<const int *>(g_bulk.p);
    struct particle_data *pp = P;
    const DdExec exec;
    bool pin_copied = false;
    try {
        Kokkos::parallel_for("gpu_domain_togo_zero", Kokkos::RangePolicy<DdExec>(exec, 0, 2 * ntask),
            KOKKOS_LAMBDA(const int t) {cnt[t] = 0;});
        Kokkos::parallel_for("gpu_domain_dest_flag_count_togo", Kokkos::RangePolicy<DdExec>(exec, 0, n),
            KOKKOS_LAMBDA(const int k) {
                const int l = leaf[k];
                const int d = (l >= 0 && l < nleaves) ? d_owners[l] : -1;
                dest[k] = d;
#ifdef SUBFIND
                if(grnr >= 0 && pp[k].GrNr != grnr) {return;}
#endif
                if(d >= 0 && d != this_task) {
                    pp[k].Type |= (32 | 16);
                    Kokkos::atomic_add(&cnt[d], 1);
                    if((pp[k].Type & 15) == 0) {Kokkos::atomic_add(&cnt[ntask + d], 1);}
                }
            });
        if(pin_cnt) {
            using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
            Kokkos::deep_copy(exec,
                Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(reinterpret_cast<int *>(pin_cnt), 2 * (size_t) ntask),
                Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(cnt, 2 * (size_t) ntask));
            pin_copied = true;
        }
        exec.fence("gpu_domain_dest_flag_count_togo");
    } catch(...) {
        dd_recover();
        gizmo_request_controlled_stop(90032009, "gpu_domain_dest_flag_and_count_togo failed after flagging exports",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 0;
    }
    if(gizmo_gpu_check_last_error("gpu_domain_dest_flag_count_togo", n) != 0) {return 0;}
    (void) grnr;
    g_dest_n = n;
    const int *h_cnt = nullptr;
    std::vector<int> h_fallback;
    if(pin_copied) {
        h_cnt = reinterpret_cast<const int *>(pin_cnt);
    } else {
        try {h_fallback.resize(2 * (size_t) ntask);} catch(const std::bad_alloc &) {
            gizmo_request_controlled_stop(90032009, "gpu_domain_dest_flag_and_count_togo host fallback OOM after flagging exports",
                                          __FILE__, __LINE__, __FUNCTION__);
            return 0;
        }
        if(!gizmo_gpu_copy_from_device_staged(h_fallback.data(), cnt, cnt_bytes)) {
            gizmo_request_controlled_stop(90032009, "gpu_domain_dest_flag_and_count_togo D2H failed after flagging exports",
                                          __FILE__, __LINE__, __FUNCTION__);
            return 0;
        }
        h_cnt = h_fallback.data();
    }
    uint64_t total_p = 0, total_g = 0;
    for(int t = 0; t < ntask; t++) {
        togo[t]     = h_cnt[t];
        togo_gas[t] = h_cnt[ntask + t];
        total_p += (uint64_t) togo[t];
        total_g += (uint64_t) togo_gas[t];
    }
    const uint64_t flagged_bytes = total_p * p_bytes + total_g * g_bytes;
    *bytes_out = flagged_bytes;
    if(flagged_bytes < max_bytes_for_bit16) {
        return 1;
    }
    /* Exceeded single-pass arena budget: clear bit 16 on every particle we flagged so domain_countToGo's
     * serial budget loop chooses the exact subset that fits without overrun. */
    if(!dd_for("gpu_domain_clear_bit16", Kokkos::RangePolicy<DdExec>(exec, 0, n), KOKKOS_LAMBDA(const int k) {
#ifdef SUBFIND
        if(grnr >= 0 && pp[k].GrNr != grnr) {return;}
#endif
        if(pp[k].Type & 16) {pp[k].Type &= ~16;}
    }, n)) {
        gizmo_request_controlled_stop(90032009, "gpu_domain_dest_flag_and_count_togo clear bit16 failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 0;
    }
    for(int t = 0; t < ntask; t++) {togo[t] = 0; togo_gas[t] = 0;}
    return 2;
}

/* Persistent page-locked host send staging, outside the mymalloc LIFO arena. */
static char  *g_pin_send_part     = nullptr;
static size_t g_pin_send_part_cap = 0;
static char  *g_pin_send_gas      = nullptr;
static size_t g_pin_send_gas_cap  = 0;
static constexpr size_t g_pin_send_slab_limit = (size_t) 640 * 1024 * 1024;
static constexpr size_t g_pin_send_retain_cap = (size_t) 128 * 1024 * 1024;

static size_t gpu_domain_pin_growth(size_t requested, size_t current)
{
    if(requested <= current) {return current;}
    if(current == 0) {return requested;}
    const size_t grown = current + current / 4;
    return (grown > requested) ? grown : requested;
}

int gpu_domain_acquire_pinned_send_host(size_t part_bytes, size_t gas_bytes,
                                        struct particle_data **part_out, struct gas_cell_data **gas_out)
{
    if(part_out) {*part_out = nullptr;}
    if(gas_out) {*gas_out = nullptr;}
    if(!part_out || !gas_out || gizmo_gpu_default_space_is_host()) {return 0;}
    /* A request larger than one bounded slab declines to the caller's exact
     * pageable fallback for this exchange; never pin an unbounded migration. */
    if(part_bytes > g_pin_send_slab_limit || gas_bytes > g_pin_send_slab_limit) {return 0;}
    size_t part_cap = gpu_domain_pin_growth(part_bytes, g_pin_send_part_cap);
    size_t gas_cap = gpu_domain_pin_growth(gas_bytes, g_pin_send_gas_cap);
    if(part_cap > g_pin_send_slab_limit) {part_cap = g_pin_send_slab_limit;}
    if(gas_cap > g_pin_send_slab_limit) {gas_cap = g_pin_send_slab_limit;}
    if(!gizmo_alloc_fits_this_rank(part_cap + gas_cap, (part_cap > 0) + (gas_cap > 0))) {return 0;}

    char *new_part = nullptr, *new_gas = nullptr;
    if(part_cap > g_pin_send_part_cap) {
        new_part = (char *) gizmo_gpu_alloc_pinned_host(part_cap, "gpu_domain_pin_send_part");
        if(!new_part) {return 0;}
    }
    if(gas_cap > g_pin_send_gas_cap) {
        new_gas = (char *) gizmo_gpu_alloc_pinned_host(gas_cap, "gpu_domain_pin_send_gas");
        if(!new_gas) {
            if(new_part) {gizmo_gpu_free_pinned_host(new_part);}
            return 0;
        }
    }
    if(new_part) {
        if(g_pin_send_part) {gizmo_gpu_free_pinned_host(g_pin_send_part);}
        g_pin_send_part = new_part; g_pin_send_part_cap = part_cap;
    }
    if(new_gas) {
        if(g_pin_send_gas) {gizmo_gpu_free_pinned_host(g_pin_send_gas);}
        g_pin_send_gas = new_gas; g_pin_send_gas_cap = gas_cap;
    }
    *part_out = (struct particle_data *) g_pin_send_part;
    *gas_out = gas_bytes ? (struct gas_cell_data *) g_pin_send_gas : nullptr;
    return 1;
}

static bool gpu_domain_copy_export_indices(unsigned long long *dst, const unsigned long long *src, int n)
{
    try {
        using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        Kokkos::deep_copy(Kokkos::View<unsigned long long *, Kokkos::HostSpace, Unm>(dst, n),
                          Kokkos::View<const unsigned long long *, DdDev, Unm>(src, n));
    } catch(...) {dd_recover(); return false;}
    return true;
}

int gpu_domain_export_order(int n, int ntask, const int *togo, const int *togo_gas,
                            long count_togo, long count_togo_gas, unsigned long long *order_out, unsigned long long *slot_order)
{
    if(!order_out || !togo || !togo_gas || count_togo <= 0 || count_togo > (long) n || count_togo_gas < 0 || count_togo_gas > count_togo) {return 0;}
    if((long long) ntask >= (1LL << 30) || g_dest_n != n || !gpu_domain_takes(n)) {return 0;}
    const int m = (int) count_togo, m_gas = (int) count_togo_gas;
    if(slot_order) {
        /* Charge the device only: growth of the order buffer plus the sort's scratch. slot_order is host memory. */
        const size_t order_bytes = (size_t) m * sizeof(unsigned long long);
        if(!gizmo_gpu_let_hbm_fits((g_bulk.cap >= order_bytes ? 0 : order_bytes) + order_bytes)) {return 0;}
    }
    unsigned long long *order = (unsigned long long *) dd_buf_reserve(g_bulk, (size_t) m * sizeof(unsigned long long), "gpu_domain_bulk");
    if(!order) {return 0;}
    struct particle_data *pp = P;
    const int *dest = (const int *) g_dest.p;

    /* 1. The flagged particles, as (bucket << 32 | slot): bucket = destination for gas, ntask + destination otherwise,
     *    so ascending order is the host packing order -- gas before non-gas, by destination, by slot. */
    int64_t total = 0;
    try {
        Kokkos::parallel_scan("gpu_domain_export_list", Kokkos::RangePolicy<DdExec>(0, n), KOKKOS_LAMBDA(const int k, int64_t &before, const bool last) {
            if((pp[k].Type & (32 + 16)) != (32 + 16)) {return;}
            const int d = dest[k];
            const bool ok = (d >= 0 && d < ntask);
            if(last && ok && before < (int64_t) m) {
                const unsigned long long b = (unsigned long long) (((pp[k].Type & 15) == 0) ? d : ntask + d);
                order[before] = (b << 32) | (unsigned long long) (unsigned int) k;
            }
            before += ok ? (int64_t) 1 : ((int64_t) 1 << 40);   /* a flagged particle with no destination spoils the count: decline */
        }, total);
    } catch(...) {dd_recover(); return 0;}
    if(gizmo_gpu_check_last_error("gpu_domain_export_list", n) || total != (int64_t) m) {return 0;}

    /* The scan's ascending slot order drives compaction. Keep it for direct
     * exchange before sorting by destination for the wire order. When both snapshots
     * fit in two nonoverlapping halves of g_pin_small_d2h, enqueue both async copies
     * around Kokkos::sort behind a single stream fence. */
    const size_t order_bytes = (size_t) m * sizeof(unsigned long long);
    const size_t pin_need = slot_order ? (2u * order_bytes) : order_bytes;
    char *pin_out = dd_pin_small_reserve(pin_need);
    const bool pin_both = (slot_order != nullptr && pin_out != nullptr);
    if(slot_order && !pin_both && !gpu_domain_copy_export_indices(slot_order, order, m)) {return 0;}
    if(!pin_out && slot_order) {pin_out = dd_pin_small_reserve(order_bytes);}

    /* 2. Sort.  Keys are distinct, so any sort yields the one order. */
    try {
        const DdExec ex;
        using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        if(pin_both) {
            Kokkos::deep_copy(ex,
                Kokkos::View<unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(
                    reinterpret_cast<unsigned char *>(pin_out), order_bytes),
                Kokkos::View<const unsigned char *, DdDev, Unm>(
                    reinterpret_cast<const unsigned char *>(order), order_bytes));
        }
        Kokkos::View<unsigned long long *, GIZMO_KOKKOS_DEVICE_SPACE, Unm> v(order, (size_t) m);
        Kokkos::sort(ex, v);
        if(pin_out) {
            unsigned char *post_pin = reinterpret_cast<unsigned char *>(pin_out) + (pin_both ? order_bytes : 0u);
            Kokkos::deep_copy(ex,
                Kokkos::View<unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(post_pin, order_bytes),
                Kokkos::View<const unsigned char *, DdDev, Unm>(
                    reinterpret_cast<const unsigned char *>(order), order_bytes));
        }
        ex.fence("gpu_domain_export_sort");
    } catch(...) {dd_recover(); return 0;}
    if(gizmo_gpu_check_last_error("gpu_domain_export_sort", m)) {return 0;}
    if(pin_both) {
        memcpy(slot_order, pin_out, order_bytes);
        memcpy(order_out, pin_out + order_bytes, order_bytes);
    } else if(pin_out) {
        memcpy(order_out, pin_out, order_bytes);
    } else if(slot_order) {
        if(!gpu_domain_copy_export_indices(order_out, order, m)) {return 0;}
    } else if(!gizmo_gpu_copy_from_device_staged(order_out, order, order_bytes)) {return 0;}

    /* A sorted bucket occupies one contiguous interval. Matching both endpoints
     * of every nonempty expected interval also detects surplus or missing rows. */
    int first = 0;
    for(int bucket = 0; bucket < 2 * ntask; ++bucket) {
        const int peer = bucket < ntask ? bucket : bucket - ntask;
        const int count = bucket < ntask ? togo_gas[peer] : togo[peer] - togo_gas[peer];
        if(count < 0 || count > m - first) {return 0;}
        if(count && ((order_out[first] >> 32) != (unsigned long long) bucket ||
                     (order_out[first + count - 1] >> 32) != (unsigned long long) bucket)) {return 0;}
        first += count;
        if(bucket == ntask - 1 && first != m_gas) {return 0;}
    }
    if(first != m) {return 0;}

    g_order_n = n; g_order_m = m;
    return 1;
}

/* Stage the export records in the order g_bulk holds into the host send buffers, then clear the flags in place. */
static int dd_pack_staged(long count_togo, long count_togo_gas, struct particle_data *part_host, struct gas_cell_data *gas_host)
{
    const int m = (int) count_togo, m_gas = (int) count_togo_gas;
    struct particle_data *pp = P;
    const struct gas_cell_data *cp = CellP;
    const size_t pb = (size_t) m * sizeof(struct particle_data), gb = (size_t) m_gas * sizeof(struct gas_cell_data);
    const size_t gb_al = (gb + 255) & ~(size_t) 255;
    char *s = (char *) dd_buf_reserve(g_pack, gb_al + pb, "gpu_domain_pack");
    if(!s) {return 0;}
    auto *gbuf = (struct gas_cell_data *) s;
    auto *pbuf = (struct particle_data *) (s + gb_al);
    const auto *order = (const unsigned long long *) g_bulk.p;
    auto fail_unmutated = [&]() {dd_recover(); return 0;};
    const unsigned long long *ord = order;
    if(!dd_gather_records_async("gpu_domain_pack_part", pbuf, (const struct particle_data *) pp, (int64_t) m, ord)) {return fail_unmutated();}
    /* the record leaves with its flags cleared, as the host pass clears them before it copies */
    if(!dd_for_async("gpu_domain_pack_unflag", Kokkos::RangePolicy<DdExec>(0, m), KOKKOS_LAMBDA(const int j) {pbuf[j].Type &= 15;})) {return fail_unmutated();}
    if(m_gas > 0 && !dd_gather_records_async("gpu_domain_pack_gas", gbuf, (const struct gas_cell_data *) cp, (int64_t) m_gas, ord)) {return fail_unmutated();}
    const bool pin_part = (part_host == (struct particle_data *) g_pin_send_part && pb <= g_pin_send_part_cap);
    const bool pin_gas = (m_gas == 0 || (gas_host == (struct gas_cell_data *) g_pin_send_gas && gb <= g_pin_send_gas_cap));
    if(pin_part && pin_gas) {
        try {
            using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
            Kokkos::deep_copy(DdExec(),
                Kokkos::View<struct particle_data *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(part_host, (size_t) m),
                Kokkos::View<const struct particle_data *, DdDev, Unm>(pbuf, (size_t) m));
            if(m_gas > 0) {
                Kokkos::deep_copy(DdExec(),
                    Kokkos::View<struct gas_cell_data *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(gas_host, (size_t) m_gas),
                    Kokkos::View<const struct gas_cell_data *, DdDev, Unm>(gbuf, (size_t) m_gas));
            }
        } catch(...) {return fail_unmutated();}
    } else {
        if(!gizmo_gpu_copy_from_device_staged(part_host, pbuf, pb)) {return 0;}
        if(m_gas > 0 && !gizmo_gpu_copy_from_device_staged(gas_host, gbuf, gb)) {return 0;}
    }
    if(!dd_fence("gpu_domain_pack_and_d2h", m)) {return 0;}

    /* 5. Only now, with the send buffers complete, clear the flags in place.  Past this point the host pass cannot run
     *    (it finds particles by these flags), so a failure here stops the run. */
    if(!dd_for("gpu_domain_unflag", Kokkos::RangePolicy<DdExec>(0, m), KOKKOS_LAMBDA(const int j) {
        pp[(int) (ord[j] & 0xFFFFFFFFull)].Type &= 15;
    }, m)) {gizmo_fatal_hard_exit_reviewed(90032002, "gpu_domain: clearing the export flags failed after packing", __FILE__, __LINE__, __FUNCTION__);}
    g_order_n = g_order_m = -1;   /* the flags it was built from are gone */
    return 1;
}

int gpu_domain_pack_exports(int n, int ntask, const int *togo, const int *togo_gas, long count_togo, long count_togo_gas,
                            unsigned long long *order_out, struct particle_data *part_host, struct gas_cell_data *gas_host)
{
    if(!part_host || (count_togo_gas > 0 && !gas_host)) {return 0;}
    if(!gpu_domain_export_order(n, ntask, togo, togo_gas, count_togo, count_togo_gas, order_out, nullptr)) {return 0;}
    return dd_pack_staged(count_togo, count_togo_gas, part_host, gas_host);
}

int gpu_domain_pack_exports_reusing_order(int n, long count_togo, long count_togo_gas,
                                          struct particle_data *part_host, struct gas_cell_data *gas_host)
{
    if(!part_host || (count_togo_gas > 0 && !gas_host) || count_togo <= 0) {return 0;}
    if(g_order_n != n || (long) g_order_m != count_togo || g_dest_n != n || !gpu_domain_takes(n)) {return 0;}
    return dd_pack_staged(count_togo, count_togo_gas, part_host, gas_host);
}

/* Direct exchange metadata uses pageable copies. MPI sees only the fixed wire windows. */
int gpu_domain_update_export_order(const unsigned long long *order, int n)
{
    g_order_n = g_order_m = -1;   /* remapped to (cell << 32 | part): no longer the fallback's export order */
    if(n == 0) {return 1;}
    try {gizmo_gpu_copy_to_device(g_bulk.p, order, (size_t) n * sizeof(*order));}
    catch(...) {dd_recover(); return 0;}
    return 1;
}

/* One direct exchange: send keys in export order, then the received keys (gas rows, then the others). */
static int g_xch_nsend = 0, g_xch_nrecv = 0, g_xch_nrecv_gas = 0, g_xch_gas_base = 0, g_xch_other_base = 0;
static int g_xch_max_slices = 0, g_xch_nrecvs = 0;
/* The active descriptor upload is leased until its kernel finishes. */
static int g_xch_nsends = 0;
static int64_t g_xch_send_words = 0, g_xch_recv_words = 0;
static const int64_t *g_xch_send_prefix = nullptr;
static const struct DomainMigrationSlice *g_xch_recv_table = nullptr;
static const int64_t *g_xch_recv_prefix = nullptr;                       /* device word prefix of that table */
static std::vector<unsigned char> g_xdesc_host;
/* Pinned host side of g_xdesc. Its upload is ordered on the exchange stream ahead of the kernel
 * that reads it; the next prepare rewrites it only after that stream has been seen idle. */
static unsigned char *g_xdesc_pin = nullptr;
static size_t g_xdesc_pin_cap = 0;
static bool g_xdesc_upload_pending = false;

static bool dd_xdesc_upload_drain(void)
{
    if(!g_xdesc_upload_pending) {return true;}
    try {DdExec().fence("gpu_domain_xdesc_upload");}
    catch(...) {dd_recover(); g_xdesc_upload_pending = false; return false;}
    g_xdesc_upload_pending = false;
    return true;
}

static void dd_xdesc_pin_free(void)
{
    (void) dd_xdesc_upload_drain();
    if(g_xdesc_pin) {gizmo_gpu_free_pinned_host(g_xdesc_pin);}
    g_xdesc_pin = nullptr;
    g_xdesc_pin_cap = 0;
}

using DdTypeField = decltype(particle_data::Type);

static size_t dd_xdesc_bytes(int slices)
{
    return 2 * (size_t) slices * sizeof(struct DomainMigrationSlice) + 2 * ((size_t) slices + 1) * sizeof(int64_t) + sizeof(int64_t);
}

static GizmoDomainMpiWindows g_domain_migration_windows = {};
static int g_domain_migration_window_bytes = 0;
static unsigned char *g_domain_pin_send[GIZMO_DOMAIN_WINDOW_SLABS] = {};
static unsigned char *g_domain_pin_recv[GIZMO_DOMAIN_WINDOW_SLABS] = {};
static bool g_domain_pin_tried[GIZMO_DOMAIN_WINDOW_SLABS] = {};

static void gpu_domain_free_migration_windows()
{
    for(auto *p : g_domain_migration_windows.send) {gizmo_gpu_free_mpi_direct(p);}
    for(auto *p : g_domain_migration_windows.recv) {gizmo_gpu_free_mpi_direct(p);}
    g_domain_migration_windows = {};
    for(int i = 0; i < GIZMO_DOMAIN_WINDOW_SLABS; ++i)
    {
        if(g_domain_pin_send[i]) {gizmo_gpu_free_pinned_host(g_domain_pin_send[i]); g_domain_pin_send[i] = nullptr;}
        if(g_domain_pin_recv[i]) {gizmo_gpu_free_pinned_host(g_domain_pin_recv[i]); g_domain_pin_recv[i] = nullptr;}
        g_domain_pin_tried[i] = false;
    }
}

int gpu_domain_migration_pin_slab(int slab, unsigned char **pin_send, unsigned char **pin_recv, size_t *cap_bytes)
{
    if(pin_send) {*pin_send = nullptr;}
    if(pin_recv) {*pin_recv = nullptr;}
    if(cap_bytes) {*cap_bytes = 0;}
    if(!gizmo_use_intranode_xpmem_pin() || slab < 0 || slab >= GIZMO_DOMAIN_WINDOW_SLABS) {return 0;}
    constexpr size_t cap = (size_t) GIZMO_LET_WINDOW_BYTES;
    if(!g_domain_pin_send[slab] || !g_domain_pin_recv[slab])
    {
        if(g_domain_pin_tried[slab]) {return 0;}
        g_domain_pin_tried[slab] = true;
        unsigned char *sb = static_cast<unsigned char *>(gizmo_gpu_alloc_pinned_host(cap, "domain_pin_send"));
        unsigned char *rb = sb ? static_cast<unsigned char *>(gizmo_gpu_alloc_pinned_host(cap, "domain_pin_recv")) : nullptr;
        if(!rb)
        {
            if(sb) {gizmo_gpu_free_pinned_host(sb);}
            return 0;
        }
        g_domain_pin_send[slab] = sb;
        g_domain_pin_recv[slab] = rb;
    }
    if(pin_send) {*pin_send = g_domain_pin_send[slab];}
    if(pin_recv) {*pin_recv = g_domain_pin_recv[slab];}
    if(cap_bytes) {*cap_bytes = cap;}
    return 1;
}

int gpu_domain_migration_copy_runs_async(unsigned char *pin_buf, unsigned char *dev_buf,
                                         const struct DomainMigrationPinRun *runs, int n_runs, int d2h)
{
    if(n_runs <= 0) {return 1;}
    if(!pin_buf || !dev_buf || !runs) {return 0;}
    const DdExec exec;
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    try {
        for(int i = 0; i < n_runs; ++i)
        {
            const size_t n = runs[i].bytes;
            if(n == 0) {continue;}
            if(d2h)
            {
                Kokkos::deep_copy(exec,
                    Kokkos::View<unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(pin_buf + runs[i].pin_off, n),
                    Kokkos::View<const unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(dev_buf + runs[i].dev_off, n));
            }
            else
            {
                Kokkos::deep_copy(exec,
                    Kokkos::View<unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(dev_buf + runs[i].dev_off, n),
                    Kokkos::View<const unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(pin_buf + runs[i].pin_off, n));
            }
        }
        return 1;
    } catch(...) {
        dd_recover();
        return 0;
    }
}

int gpu_domain_migration_window_bytes(void)
{
    if(g_domain_migration_window_bytes) {return g_domain_migration_window_bytes;}
    constexpr int large = GIZMO_DOMAIN_MIGRATION_WINDOW_BYTES;
    int bytes = GIZMO_LET_WINDOW_BYTES;
    if(gizmo_gpu_let_hbm_fits(2ULL * GIZMO_DOMAIN_WINDOW_SLABS * large))
    {
        try {
            bytes = large;
            for(int i = 0; i < GIZMO_DOMAIN_WINDOW_SLABS; ++i)
            {
                auto &send = g_domain_migration_windows.send[i];
                auto &recv = g_domain_migration_windows.recv[i];
                send = static_cast<unsigned char *>(gizmo_gpu_alloc_mpi_direct(large, "domain_migration_send"));
                recv = static_cast<unsigned char *>(gizmo_gpu_alloc_mpi_direct(large, "domain_migration_recv"));
                if(!send || !recv) {bytes = GIZMO_LET_WINDOW_BYTES; break;}
            }
        } catch(...) {bytes = GIZMO_LET_WINDOW_BYTES;}
    }
    const int rc = MPI_Allreduce(MPI_IN_PLACE, &bytes, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(rc != MPI_SUCCESS) {gizmo_fatal_fast_exit(rc, "domain migration window vote failed");}
    /* Any rejected allocation is still private: no slab has been posted to MPI. */
    if(bytes != large) {gpu_domain_free_migration_windows();}
    g_domain_migration_window_bytes = bytes;
    return bytes;
}

int gpu_domain_migration_windows(GizmoDomainMpiWindows *windows)
{
    if(g_domain_migration_window_bytes == GIZMO_DOMAIN_MIGRATION_WINDOW_BYTES)
    {
        *windows = g_domain_migration_windows;
        return 1;
    }
    return gizmo_gpu_domain_mpi_windows(windows);
}

static int g_xch_window_bytes = 0;

int gpu_domain_exchange_begin(int nsend, const peanokey *send_keys, int nrecv, int nrecv_gas,
                              int gas_base, int other_base, int max_slices, int window_bytes)
{
    g_xch_max_slices = g_xch_nsends = g_xch_nrecvs = 0;
    g_xch_recv_table = nullptr; g_xch_recv_prefix = nullptr;
    if(nsend < 0 || nrecv < 0 || nrecv_gas < 0 || nrecv_gas > nrecv || max_slices <= 0 || (nsend && !send_keys && g_keys_n != NumPart)) {return 0;}
    if(nsend && (g_order_m != nsend || g_order_n != NumPart)) {return 0;}   /* the wire gathers through the current export order */
    const size_t key_bytes = ((size_t) nsend + (size_t) nrecv) * sizeof(peanokey);
    const size_t desc_bytes = dd_xdesc_bytes(max_slices);
    const size_t grow = (g_xkeys.cap >= key_bytes ? 0 : dd_cache_rounded_bytes(key_bytes))
                      + (g_xdesc.cap >= desc_bytes ? 0 : dd_cache_rounded_bytes(desc_bytes));
    if(grow && !gizmo_gpu_let_hbm_fits(grow)) {return 0;}
    if(!dd_xdesc_upload_drain()) {return 0;}
    if(g_xdesc_pin_cap < desc_bytes) {
        /* Optional: without the pinned mirror prepare uploads through the blocking copy. */
        dd_xdesc_pin_free();
        const size_t pin_bytes = dd_cache_rounded_bytes(desc_bytes);
        g_xdesc_pin = static_cast<unsigned char *>(gizmo_gpu_alloc_pinned_host(pin_bytes, "gpu_domain_xdesc_pin"));
        g_xdesc_pin_cap = g_xdesc_pin ? pin_bytes : 0;
    }
    try {
        if(!dd_buf_reserve(g_xkeys, key_bytes, "gpu_domain_xkeys") || !dd_buf_reserve(g_xdesc, desc_bytes, "gpu_domain_xdesc")) {return 0;}
        if(!g_xdesc_pin) {g_xdesc_host.reserve(desc_bytes);}
        if(nsend && send_keys) {
            gizmo_gpu_copy_to_device(g_xkeys.p, send_keys, (size_t) nsend * sizeof(peanokey));
        } else if(nsend) {
            const auto *keys = static_cast<const peanokey *>(g_keys.p);
            const auto *order = static_cast<const unsigned long long *>(g_bulk.p);
            auto *packed = static_cast<peanokey *>(g_xkeys.p);
            if(!dd_for_async("gpu_domain_exchange_gather_keys", Kokkos::RangePolicy<DdExec>(0, nsend),
                             KOKKOS_LAMBDA(const int j) {packed[j] = keys[(uint32_t) order[j]];})) {return 0;}
        }
    } catch(...) {dd_recover(); return 0;}
    g_xch_nsend = nsend; g_xch_nrecv = nrecv; g_xch_nrecv_gas = nrecv_gas;
    g_xch_gas_base = gas_base; g_xch_other_base = other_base;
    g_xch_window_bytes = window_bytes;
    g_xch_max_slices = max_slices;
    return 1;
}

/* Bounds of one message in the window and of its rows; the word count of a row of its kind. */
static bool dd_xslice_ok(const struct DomainMigrationSlice &s, bool recv, int ntask)
{
    const bool gas = s.stream >= 0 && s.stream < ntask;
    if(s.stream < 0 || s.stream >= 2 * ntask || s.count <= 0 || s.first < 0 || s.offset < 0 || s.bytes <= 0 ||
       s.bytes > g_xch_window_bytes - s.offset) {return false;}
    const long long c = s.count;
    if(c * (long long) sizeof(struct particle_data) > s.gas_offset || s.gas_offset > s.key_offset ||
       (gas ? s.gas_offset + c * (long long) sizeof(struct gas_cell_data) : (long long) s.gas_offset) > s.key_offset ||
       s.key_offset + c * (long long) sizeof(peanokey) > s.bytes) {return false;}
    if(!recv) {return (long long) s.first + c <= g_xch_nsend;}
    return gas ? (s.first >= g_xch_gas_base && (long long) s.first + c <= (long long) g_xch_gas_base + g_xch_nrecv_gas)
               : (s.first >= g_xch_other_base &&
                  (long long) s.first + c <= (long long) g_xch_other_base + (g_xch_nrecv - g_xch_nrecv_gas));
}

int gpu_domain_exchange_prepare(const struct DomainMigrationSlice *sends, int nsends,
                                const struct DomainMigrationSlice *recvs, int nrecvs)
{
    constexpr int64_t NWP = DdWord<struct particle_data>::count;
    constexpr int64_t NWC = DdWord<struct gas_cell_data>::count;
    constexpr int64_t NWK = DdWord<peanokey>::count;
    g_xch_nsends = g_xch_nrecvs = 0;
    if(nsends < 0 || nrecvs < 0 || nsends > g_xch_max_slices || nrecvs > g_xch_max_slices) {return 0;}
    if(!nsends && !nrecvs) {return 1;}
    const int ntask = NTask;
    /* Host table, one upload: send slices | recv slices | send word prefix | recv word prefix. */
    const size_t sz = sizeof(struct DomainMigrationSlice);
    const size_t off_recv = (size_t) nsends * sz, off_sp = off_recv + (size_t) nrecvs * sz;
    const size_t off_rp = off_sp + ((size_t) nsends + 1) * sizeof(int64_t);
    const size_t total = off_rp + ((size_t) nrecvs + 1) * sizeof(int64_t);
    if(total > g_xdesc.cap) {return 0;}
    const bool pinned = g_xdesc_pin && g_xdesc_pin_cap >= total;
    if(pinned && !dd_xdesc_upload_drain()) {return 0;}
    if(!pinned) {try {g_xdesc_host.resize(total);} catch(...) {return 0;}}
    unsigned char *h = pinned ? g_xdesc_pin : g_xdesc_host.data();
    if(nsends) {memcpy(h, sends, (size_t) nsends * sz);}
    if(nrecvs) {memcpy(h + off_recv, recvs, (size_t) nrecvs * sz);}
    auto prefix = [&](const struct DomainMigrationSlice *t, int n, bool recv, size_t off) {
        int64_t words = 0;
        for(int i = 0; i < n; ++i) {
            if(!dd_xslice_ok(t[i], recv, ntask)) {return (int64_t) -1;}
            memcpy(h + off + (size_t) i * sizeof(int64_t), &words, sizeof(words));
            words += (int64_t) t[i].count * (NWP + (t[i].stream < ntask ? NWC : 0) + NWK);
        }
        memcpy(h + off + (size_t) n * sizeof(int64_t), &words, sizeof(words));
        return words;
    };
    const int64_t send_words = prefix(sends, nsends, false, off_sp);
    const int64_t recv_words = prefix(recvs, nrecvs, true, off_rp);
    if(send_words < 0 || recv_words < 0) {return 0;}
    using WP = DdWord<struct particle_data>::type;
    static_assert(offsetof(struct particle_data, Type) % sizeof(WP) + sizeof(DdTypeField) <= sizeof(WP),
                  "the particle Type field must fit in one wire word");
    unsigned char *d = (unsigned char *) g_xdesc.p;
    try {
        if(pinned) {
            using Bytes = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
            Kokkos::deep_copy(DdExec(), Kokkos::View<unsigned char *, DdDev, Bytes>(d, total),
                              Kokkos::View<const unsigned char *, Kokkos::HostSpace, Bytes>(h, total));
            g_xdesc_upload_pending = true;
        } else {
            gizmo_gpu_copy_to_device(d, h, total);
        }
    } catch(...) {dd_recover(); g_xdesc_upload_pending = false; return 0;}
    g_xch_send_prefix = (const int64_t *) (d + off_sp);
    g_xch_recv_table = (const struct DomainMigrationSlice *) (d + off_recv);
    g_xch_recv_prefix = (const int64_t *) (d + off_rp);
    g_xch_nsends = nsends;
    g_xch_nrecvs = nrecvs;
    g_xch_send_words = send_words;
    g_xch_recv_words = recv_words;
    return 1;
}

int gpu_domain_exchange_encode(unsigned char *window_send, bool remapped, bool async)
{
    using WP = DdWord<struct particle_data>::type;
    using WC = DdWord<struct gas_cell_data>::type;
    using WK = DdWord<peanokey>::type;
    constexpr int64_t NWP = DdWord<struct particle_data>::count;
    constexpr int64_t NWC = DdWord<struct gas_cell_data>::count;
    constexpr int64_t NWK = DdWord<peanokey>::count;
    if(!g_xch_nsends) {return 1;}
    if(!window_send) {return 0;}
    /* Clear the export flags on the wire, as the host pass does before copying. */
    constexpr int64_t type_word = offsetof(struct particle_data, Type) / sizeof(WP);
    constexpr int64_t type_in = offsetof(struct particle_data, Type) % sizeof(WP);
    const auto *tab = (const struct DomainMigrationSlice *) g_xdesc.p;
    const auto *pre = g_xch_send_prefix;
    const int ntask = NTask;
    const unsigned long long *order = (const unsigned long long *) g_bulk.p;
    const unsigned char *pb = (const unsigned char *) P, *cb = (const unsigned char *) CellP;
    const unsigned char *kb = (const unsigned char *) g_xkeys.p;
    unsigned char *win = window_send;
    const int ns = g_xch_nsends;
    const DdExec exec;
    if(!dd_for_async("gpu_domain_exchange_encode", DdIdx64(exec, 0, g_xch_send_words), KOKKOS_LAMBDA(const int64_t t) {
        int lo = 0, hi = ns;
        while(hi - lo > 1) {const int mid = lo + (hi - lo) / 2; if(pre[mid] <= t) {lo = mid;} else {hi = mid;}}
        const struct DomainMigrationSlice s = tab[lo];
        const bool gas = s.stream < ntask;
        const int64_t wpr = NWP + (gas ? NWC : 0) + NWK;
        const int64_t local = t - pre[lo], j = local / wpr;
        int64_t w = local - j * wpr;
        const unsigned long long ord = order[s.first + j];
        unsigned char *out = win + s.offset;
        if(w < NWP) {
            const int64_t k = (int64_t) (ord & 0xFFFFFFFFull);
            WP tmp;
            memcpy(&tmp, pb + (k * NWP + w) * (int64_t) sizeof(WP), sizeof(WP));
            if(w == type_word) {
                DdTypeField ty;
                memcpy(&ty, (unsigned char *) &tmp + type_in, sizeof(ty));
                ty &= 15;
                memcpy((unsigned char *) &tmp + type_in, &ty, sizeof(ty));
            }
            memcpy(out + (j * NWP + w) * (int64_t) sizeof(WP), &tmp, sizeof(WP));
            return;
        }
        w -= NWP;
        if(gas) {
            if(w < NWC) {
                const int64_t k = (int64_t) ((remapped ? (ord >> 32) : ord) & 0xFFFFFFFFull);
                WC tmp;
                memcpy(&tmp, cb + (k * NWC + w) * (int64_t) sizeof(WC), sizeof(WC));
                memcpy(out + s.gas_offset + (j * NWC + w) * (int64_t) sizeof(WC), &tmp, sizeof(WC));
                return;
            }
            w -= NWC;
        }
        WK tmp;
        memcpy(&tmp, kb + (((int64_t) s.first + j) * NWK + w) * (int64_t) sizeof(WK), sizeof(WK));
        memcpy(out + s.key_offset + (j * NWK + w) * (int64_t) sizeof(WK), &tmp, sizeof(WK));
    })) {return 0;}
    if(async) {return 1;}
    g_xdesc_upload_pending = false;   /* dd_fence drains the stream either way */
    return dd_fence("gpu_domain_exchange_encode", g_xch_send_words);
}

int gpu_domain_exchange_decode(const unsigned char *window_recv, bool async)
{
    using WP = DdWord<struct particle_data>::type;
    using WC = DdWord<struct gas_cell_data>::type;
    using WK = DdWord<peanokey>::type;
    constexpr int64_t NWP = DdWord<struct particle_data>::count;
    constexpr int64_t NWC = DdWord<struct gas_cell_data>::count;
    constexpr int64_t NWK = DdWord<peanokey>::count;
    if(!g_xch_nrecvs) {return 1;}
    if(!window_recv) {return 0;}
    const auto *tab = g_xch_recv_table;
    const auto *pre = g_xch_recv_prefix;
    unsigned char *pb = (unsigned char *) P, *cb = (unsigned char *) CellP;
    unsigned char *kb = (unsigned char *) g_xkeys.p;
    const int ntask = NTask, nr = g_xch_nrecvs;
    const int64_t gas_key0 = g_xch_nsend - (int64_t) g_xch_gas_base;
    const int64_t other_key0 = (int64_t) g_xch_nsend + g_xch_nrecv_gas - (int64_t) g_xch_other_base;
    const unsigned char *win = window_recv;
    const DdExec exec;
    if(!dd_for_async("gpu_domain_exchange_decode", DdIdx64(exec, 0, g_xch_recv_words), KOKKOS_LAMBDA(const int64_t t) {
        int lo = 0, hi = nr;
        while(hi - lo > 1) {const int mid = lo + (hi - lo) / 2; if(pre[mid] <= t) {lo = mid;} else {hi = mid;}}
        const struct DomainMigrationSlice s = tab[lo];
        const bool gas = s.stream < ntask;
        const int64_t wpr = NWP + (gas ? NWC : 0) + NWK;
        /* The word prefix selects a descriptor. The source-rank row cursor in
         * s.first fixes the destination regardless of MPI completion or slab order. */
        const int64_t local = t - pre[lo], j = local / wpr, k = (int64_t) s.first + j;
        int64_t w = local - j * wpr;
        const unsigned char *in = win + s.offset;
        if(w < NWP) {
            WP tmp;
            memcpy(&tmp, in + (j * NWP + w) * (int64_t) sizeof(WP), sizeof(WP));
            memcpy(pb + (k * NWP + w) * (int64_t) sizeof(WP), &tmp, sizeof(WP));
            return;
        }
        w -= NWP;
        if(gas) {
            if(w < NWC) {
                WC tmp;
                memcpy(&tmp, in + s.gas_offset + (j * NWC + w) * (int64_t) sizeof(WC), sizeof(WC));
                memcpy(cb + (k * NWC + w) * (int64_t) sizeof(WC), &tmp, sizeof(WC));
                return;
            }
            w -= NWC;
        }
        WK tmp;
        memcpy(&tmp, in + s.key_offset + (j * NWK + w) * (int64_t) sizeof(WK), sizeof(WK));
        memcpy(kb + ((k + (gas ? gas_key0 : other_key0)) * NWK + w) * (int64_t) sizeof(WK), &tmp, sizeof(WK));
    })) {return 0;}
    if(async) {return 1;}
    g_xdesc_upload_pending = false;
    return dd_fence("gpu_domain_exchange_decode", g_xch_recv_words);
}

/* Encode/decode use this same default execution-space instance. There is one
 * outstanding kernel, so querying the stream requires no event or extra stream. */
int gpu_domain_exchange_query(bool block)
{
    const DdExec exec;
    if(!block)
    {
#if defined(KOKKOS_ENABLE_HIP) && defined(__HIPCC__)
        const auto status = hipStreamQuery(exec.hip_stream());
        if(status == hipErrorNotReady) {return 0;}
        if(status != hipSuccess) {dd_recover(); return -1;}
#elif defined(KOKKOS_ENABLE_CUDA) && defined(__CUDACC__)
        const auto status = cudaStreamQuery(exec.cuda_stream());
        if(status == cudaErrorNotReady) {return 0;}
        if(status != cudaSuccess) {dd_recover(); return -1;}
#else
        try {exec.fence("gpu_domain_exchange");}
        catch(...) {dd_recover(); return -1;}
#endif
    }
    else
    {
        try {exec.fence("gpu_domain_exchange");}
        catch(...) {dd_recover(); g_xdesc_upload_pending = false; return -1;}
    }
    g_xdesc_upload_pending = false;   /* the stream is idle */
    return gizmo_gpu_check_last_error("gpu_domain_exchange", 0) == 0 ? 1 : -1;
}

int gpu_domain_exchange_recv_keys(peanokey *gas_dst, int nrecv_gas, peanokey *other_dst, int nrecv_other)
{
    if(nrecv_gas != g_xch_nrecv_gas || nrecv_other != g_xch_nrecv - g_xch_nrecv_gas) {return 0;}
    const peanokey *keys = (const peanokey *) g_xkeys.p + g_xch_nsend;
    return (!nrecv_gas || gizmo_gpu_copy_from_device_staged(gas_dst, keys, (size_t) nrecv_gas * sizeof(peanokey))) &&
           (!nrecv_other || gizmo_gpu_copy_from_device_staged(other_dst, keys + nrecv_gas, (size_t) nrecv_other * sizeof(peanokey)));
}

void *gpu_domain_resize_device_rows(const void *src, size_t bytes, size_t prefix, const char *label, size_t arena_bytes,
                                    struct GpuResizeTiming *timing)
{
#ifdef KOKKOS_ENABLE_HIP
    if(!src || prefix < (4ULL << 20) || prefix > bytes || bytes > SIZE_MAX - prefix ||
       gizmo_gpu_memory_is_host_coherent() || !gizmo_particle_storage_device_reads_in_place() ||
       !gizmo_gpu_let_hbm_fits(bytes + prefix)) {return nullptr;}

    int device = 0;
    if(hipGetDevice(&device) != hipSuccess) {(void) hipGetLastError(); return nullptr;}
    /* The allocator applies placement without touching the fresh pages. Confirm
     * the new capacity still qualifies for the device policy before committing HBM. */
    double t0 = my_second();
    auto *fresh = static_cast<unsigned char *>(gpu_particles_uvm_alloc_zero_tail(bytes, bytes, label, arena_bytes));
    if(!fresh) {return nullptr;}
    int preferred = hipCpuDeviceId;
    if(hipMemRangeGetAttribute(&preferred, sizeof(preferred), hipMemRangeAttributePreferredLocation,
                               fresh, bytes) != hipSuccess || preferred != device)
      {
        (void) hipGetLastError();
        gpu_particles_uvm_free(fresh);
        return nullptr;
      }
    if(timing) {timing->alloc += timediff(t0, my_second());}
    /* Map every fresh page (and the live source rows, should a host pass have pulled any of them
     * over) in batched driver calls: a first-touch write would fault its pages over one by one.
     * Then zero the tail and copy the live rows with kernels on the same stream: on managed HBM a
     * word-copy kernel runs ~50x faster than hipMemcpyAsync (Frontier MI250X, 2.1 GB: 5 ms vs 255 ms). */
    const DdExec exec;
    const auto stream = exec.hip_stream();
    auto sync = [&](const char *what) {
        if(hipStreamSynchronize(stream) != hipSuccess)
          {gizmo_fatal_hard_exit_reviewed(90032008, what, __FILE__, __LINE__, __FUNCTION__);}
    };
    t0 = my_second();
    bool submitted = hipMemPrefetchAsync(fresh, bytes, device, stream) == hipSuccess &&
                     hipMemPrefetchAsync(src, prefix, device, stream) == hipSuccess;
    if(!submitted) {(void) hipGetLastError();}
    sync("domain capacity migration: prefetch failed");
    if(timing) {timing->prefetch += timediff(t0, my_second());}
    t0 = my_second();
    submitted = submitted && (prefix == bytes || hipMemsetAsync(fresh + prefix, 0, bytes - prefix, stream) == hipSuccess);
    if(!submitted) {(void) hipGetLastError();}
    /* The copy uses the same stream and disjoint bytes. Its completion wait
     * also drains zeroing, so zero records submission and copy includes the drain. */
    if(timing) {timing->zero += timediff(t0, my_second());}
    t0 = my_second();
    if(submitted) {
        /* Both buffers come from the SharedSpace allocator, so they are at least 8-byte aligned. */
        const int64_t words = (int64_t) (prefix / sizeof(uint64_t));
        const size_t tail = prefix - (size_t) words * sizeof(uint64_t);
        const unsigned char *sb = static_cast<const unsigned char *>(src);
        unsigned char *db = fresh;
        submitted = dd_for_async("gpu_domain_resize_copy", DdIdx64(exec, 0, words), KOKKOS_LAMBDA(const int64_t w) {
            uint64_t v;
            memcpy(&v, sb + w * (int64_t) sizeof(uint64_t), sizeof(v));
            memcpy(db + w * (int64_t) sizeof(uint64_t), &v, sizeof(v));
        }) && (!tail || hipMemcpyAsync(fresh + (prefix - tail), sb + (prefix - tail), tail, hipMemcpyDeviceToDevice, stream) == hipSuccess);
        if(!submitted) {(void) hipGetLastError();}
    }
    sync("domain capacity migration: HIP stream failed");
    if(timing) {timing->copy += timediff(t0, my_second());}
    if(submitted && gizmo_gpu_check_last_error("gpu_domain_resize_copy", 0) == 0) {return fresh;}
    gpu_particles_uvm_free(fresh);
#else
    (void) src; (void) bytes; (void) prefix; (void) label; (void) arena_bytes; (void) timing;
#endif
    return nullptr;
}

void gpu_domain_release_mpi_direct(void)
{
    gpu_domain_free_migration_windows();
    g_domain_migration_window_bytes = 0;
    dd_buf_free(g_topwalk);
    g_topwalk_valid = 0;
    g_topwalk_ntop  = 0;
    if(g_pin_small_d2h) {gizmo_gpu_free_pinned_host(g_pin_small_d2h); g_pin_small_d2h = nullptr; g_pin_small_d2h_cap = 0;}
}


int gpu_domain_reserve_exchange_moves(int n_moves, size_t park_bytes)
{
    const size_t bytes = 2 * (size_t) n_moves * sizeof(int);
    const size_t extra = park_bytes + (g_small.cap >= bytes ? 0 : bytes);
    if(extra && !gizmo_gpu_let_hbm_fits(extra)) {return 0;}
    return !n_moves || dd_buf_reserve(g_small, bytes, "gpu_domain_small");
}

int gpu_domain_move_records(const int *dst, const int *src, int n_moves, int with_cells, bool direct, bool cells_only)
{
    if(n_moves <= 0) {return 1;}
    if(!dst || !src || (!direct && !gpu_domain_takes(NumPart))) {return 0;}
    const size_t bytes = (size_t) n_moves * sizeof(int);
    /* direct: gpu_domain_reserve_exchange_moves sized g_small before the exchange posted anything */
    int *lists = (int *) (direct ? (g_small.cap >= 2 * bytes ? g_small.p : nullptr)
                                 : dd_buf_reserve(g_small, 2 * bytes, "gpu_domain_small"));
    if(!lists) {return 0;}
    if(direct) {
        try {
            gizmo_gpu_copy_to_device(lists, dst, bytes);
            gizmo_gpu_copy_to_device(lists + n_moves, src, bytes);
        } catch(...) {dd_recover(); return 0;}
    } else {
        struct gizmo_gpu_copy_region regs[2] = {{lists, dst, bytes}, {lists + n_moves, src, bytes}};
        if(!gizmo_gpu_copy_to_device_staged_batch(regs, 2)) {return 0;}
    }
    /* Once any mutating kernel is submitted, host fallback cannot safely replay potentially
     * overwritten slots: report -1 and request controlled stop on post-launch error. */
    if((!cells_only && !dd_move_records_async("gpu_domain_move_part", P, lists, lists + n_moves, (int64_t) n_moves))
       || (with_cells && !dd_move_records_async("gpu_domain_move_gas", CellP, lists, lists + n_moves, (int64_t) n_moves))
       || !dd_fence("gpu_domain_move_all", n_moves)) {
        gizmo_request_controlled_stop(90032003, "gpu_domain_move_records failed after mutating launch",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}

int gpu_domain_exchange_compact_batch(const struct GpuDomainCompactBatch *batch)
{
    if(!batch) {return 0;}
    const int n_pp = batch->n_park_part > 0 ? batch->n_park_part : 0;
    const int n_pc = batch->n_park_cell > 0 ? batch->n_park_cell : 0;
    const int n_g  = batch->n_gas > 0 ? batch->n_gas : 0;
    const int n_o  = batch->n_other > 0 ? batch->n_other : 0;
    const int n_sh = (batch->shift_count > 0 && batch->shift_dst != batch->shift_src) ? batch->shift_count : 0;
    if(n_pp == 0 && n_pc == 0 && n_g == 0 && n_o == 0 && n_sh == 0) {return 1;}
    if((n_pp && (!batch->park_part_dst || !batch->park_part_src))
       || (n_pc && (!batch->park_cell_dst || !batch->park_cell_src))
       || (n_g  && (!batch->gas_dst || !batch->gas_src))
       || (n_o  && (!batch->other_dst || !batch->other_src))) {return 0;}
    if(n_sh > 0) {
        const long long gap = (long long) batch->shift_dst - (long long) batch->shift_src;
        if((gap < 0 ? -gap : gap) < (long long) n_sh) {return 0;}
    }

    const size_t total_pairs = (size_t) n_pp + (size_t) n_pc + (size_t) n_g + (size_t) n_o;
    const size_t total_bytes = 2u * total_pairs * sizeof(int);
    int *lists = nullptr;
    if(total_bytes > 0) {
        if(g_small.cap < total_bytes || !g_small.p) {return 0;}
        lists = static_cast<int *>(g_small.p);
        char *pin_h2d = dd_pin_small_reserve(total_bytes);
        if(pin_h2d) {
            int *h_cur = reinterpret_cast<int *>(pin_h2d);
            auto pack = [&](const int *dst, const int *src, int n) {
                if(n <= 0) {return;}
                memcpy(h_cur, dst, (size_t) n * sizeof(int)); h_cur += n;
                memcpy(h_cur, src, (size_t) n * sizeof(int)); h_cur += n;
            };
            pack(batch->park_part_dst, batch->park_part_src, n_pp);
            pack(batch->park_cell_dst, batch->park_cell_src, n_pc);
            pack(batch->gas_dst,       batch->gas_src,       n_g);
            pack(batch->other_dst,     batch->other_src,     n_o);
            try {
                using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                const DdExec ex;
                Kokkos::deep_copy(ex,
                    Kokkos::View<unsigned char *, DdDev, Unm>(reinterpret_cast<unsigned char *>(lists), total_bytes),
                    Kokkos::View<const unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(
                        reinterpret_cast<const unsigned char *>(pin_h2d), total_bytes));
            } catch(...) {dd_recover(); return 0;}
        } else {
            struct gizmo_gpu_copy_region regs[8];
            int nr = 0;
            int *d_cur = lists;
            auto add_reg = [&](const int *dst, const int *src, int n) {
                if(n <= 0) {return;}
                const size_t b = (size_t) n * sizeof(int);
                regs[nr++] = {d_cur, dst, b}; d_cur += n;
                regs[nr++] = {d_cur, src, b}; d_cur += n;
            };
            add_reg(batch->park_part_dst, batch->park_part_src, n_pp);
            add_reg(batch->park_cell_dst, batch->park_cell_src, n_pc);
            add_reg(batch->gas_dst,       batch->gas_src,       n_g);
            add_reg(batch->other_dst,     batch->other_src,     n_o);
            if(!gizmo_gpu_copy_to_device_staged_batch(regs, nr)) {return 0;}
        }
    }

    int *d_cur = lists;
    bool ok = true;
    if(ok && n_pp > 0) {
        const int *d_dst = d_cur; const int *d_src = d_cur + n_pp; d_cur += 2 * n_pp;
        ok = dd_move_records_async("gpu_domain_move_part", P, d_dst, d_src, (int64_t) n_pp);
    }
    if(ok && n_pc > 0) {
        const int *d_dst = d_cur; const int *d_src = d_cur + n_pc; d_cur += 2 * n_pc;
        ok = dd_move_records_async("gpu_domain_move_gas", CellP, d_dst, d_src, (int64_t) n_pc);
    }
    if(ok && n_g > 0) {
        const int *d_dst = d_cur; const int *d_src = d_cur + n_g; d_cur += 2 * n_g;
        ok = dd_move_records_async("gpu_domain_move_part", P, d_dst, d_src, (int64_t) n_g)
          && dd_move_records_async("gpu_domain_move_gas", CellP, d_dst, d_src, (int64_t) n_g);
    }
    if(ok && n_o > 0) {
        const int *d_dst = d_cur; const int *d_src = d_cur + n_o; d_cur += 2 * n_o;
        ok = dd_move_records_async("gpu_domain_move_part", P, d_dst, d_src, (int64_t) n_o);
    }
    if(ok && n_sh > 0) {
        struct particle_data *pp = P;
        ok = dd_gather_records_async("gpu_domain_move_range", pp + batch->shift_dst,
                                     (const struct particle_data *) (pp + batch->shift_src),
                                     (int64_t) n_sh, (const unsigned long long *) nullptr);
    }
    const bool fenced = dd_fence("gpu_domain_exchange_compact_batch", (long long) (total_pairs + (size_t) n_sh));
    if(!ok || !fenced) {
        gizmo_request_controlled_stop(90032003, "gpu_domain_exchange_compact_batch failed after mutating launch",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}


int gpu_domain_swap_records(const int *a, const int *b, int n_swaps, int with_cells)
{
    if(n_swaps <= 0) {return 1;}
    if(!a || !b || !gpu_domain_takes(NumPart)) {return 0;}
    int *lists = (int *) dd_buf_reserve(g_small, 2 * (size_t) n_swaps * sizeof(int), "gpu_domain_small");
    if(!lists) {return 0;}
    struct gizmo_gpu_copy_region regs[2] = {
        {lists, a, (size_t) n_swaps * sizeof(int)},
        {lists + n_swaps, b, (size_t) n_swaps * sizeof(int)}
    };
    if(!gizmo_gpu_copy_to_device_staged_batch(regs, 2)) {return 0;}
    if(!dd_swap_records_async("gpu_domain_swap_part", P, lists, lists + n_swaps, (int64_t) n_swaps)
       || (with_cells && !dd_swap_records_async("gpu_domain_swap_gas", CellP, lists, lists + n_swaps, (int64_t) n_swaps))
       || !dd_fence("gpu_domain_swap_all", n_swaps)) {
        gizmo_request_controlled_stop(90032004, "gpu_domain_swap_records failed after mutating launch",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}


int gpu_domain_move_records_two_phase(const int *gas_dst, const int *gas_src, int n_gas_moves,
                                      const int *ng_dst, const int *ng_src, int n_ng_moves)
{
    if(n_gas_moves <= 0 && n_ng_moves <= 0) {return 1;}
    if((n_gas_moves > 0 && (!gas_dst || !gas_src)) || (n_ng_moves > 0 && (!ng_dst || !ng_src))) {return 0;}
    if(!gpu_domain_takes(NumPart)) {return 0;}
    const size_t n_gas = (n_gas_moves > 0) ? (size_t) n_gas_moves : 0;
    const size_t n_ng  = (n_ng_moves  > 0) ? (size_t) n_ng_moves  : 0;
    const size_t total_ints = 2 * (n_gas + n_ng);
    /* Stage BOTH index sets before launching any mutating kernel so a pre-launch decline
     * leaves P[]/CellP[] completely untouched. */
    int *lists = (int *) dd_buf_reserve(g_small, total_ints * sizeof(int), "gpu_domain_small");
    if(!lists) {return 0;}
    struct gizmo_gpu_copy_region regs[4];
    int n_regs = 0;
    int *d_gas_dst = lists;
    int *d_gas_src = d_gas_dst + n_gas;
    int *d_ng_dst  = d_gas_src + n_gas;
    int *d_ng_src  = d_ng_dst  + n_ng;
    if(n_gas > 0) {
        regs[n_regs++] = {d_gas_dst, gas_dst, n_gas * sizeof(int)};
        regs[n_regs++] = {d_gas_src, gas_src, n_gas * sizeof(int)};
    }
    if(n_ng > 0) {
        regs[n_regs++] = {d_ng_dst, ng_dst, n_ng * sizeof(int)};
        regs[n_regs++] = {d_ng_src, ng_src, n_ng * sizeof(int)};
    }
    if(!gizmo_gpu_copy_to_device_staged_batch(regs, n_regs)) {return 0;}

    int ok = 1;
    if(n_gas > 0) {
        ok = dd_move_records_async("gpu_domain_rearrange_gas_p", P, d_gas_dst, d_gas_src, (int64_t) n_gas)
          && dd_move_records_async("gpu_domain_rearrange_gas_c", CellP, d_gas_dst, d_gas_src, (int64_t) n_gas);
    }
    if(ok && n_ng > 0) {
        ok = dd_move_records_async("gpu_domain_rearrange_ng_p", P, d_ng_dst, d_ng_src, (int64_t) n_ng);
    }
    if(ok && !dd_fence("gpu_domain_rearrange_all", (long long) (n_gas + n_ng))) {ok = 0;}
    if(!ok) {
        gizmo_request_controlled_stop(90032005, "gpu_domain_move_records_two_phase failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}


int gpu_domain_find_closest_eligible_gas(int ngas, double px, double py, double pz, int *best_j_out)
{
#if defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY
    return 0;
#endif
    if(ngas <= 0 || !best_j_out || !P || !CellP || !gpu_domain_device_storage_active() || !gpu_domain_takes(ngas)) {return 0;}

    /* These live shared records need no All mirror. The launch sees prior host writes and
     * the scalar reduction completes before the caller resumes spawning on the host. */
    ClosestEligibleGas::value_type best;
    try {
        Kokkos::parallel_reduce("gpu_domain_closest_eligible_gas", Kokkos::RangePolicy<DdExec>(0, ngas),
                                ClosestEligibleGas{P, CellP, px, py, pz}, best);
    } catch(...) {dd_recover(); return 0;}
    if(gizmo_gpu_check_last_error("gpu_domain_closest_eligible_gas", ngas)) {return 0;}
    /* Some host compilers contract the sum of squares. Keep the original host result
     * if rounding could alter the distance cutoff or the order of the first two
     * candidates. The bound covers both evaluations of the nonnegative sum. */
    const double cutoff = MAX_REAL_NUMBER;
    const double tolerance = 8 * (DBL_EPSILON * best.r2 + DBL_MIN);
    if(best.index >= 0 &&
       (fabs(best.r2 - cutoff) <= tolerance ||
        (best.r2 < cutoff && best.runner_up_r2 - best.r2 <= tolerance))) {return 0;}
    *best_j_out = best.r2 < cutoff ? best.index : -1;
    return 1;
}

int gpu_domain_rearrange_find_type_swaps(int ngas, int n, int *gas_bad_out, int *nongas_gas_out,
                                         int max_swaps, int *n_gas_bad_out, int *n_nongas_gas_out)
{
    if(!n_gas_bad_out || !n_nongas_gas_out || ngas <= 0 || ngas >= n || max_swaps < 0 || !gpu_domain_takes(n)) {return 0;}
    auto phase = particle_arena::device_begin(particle_arena::fields(particle_arena::FG_GEOM), 0,
                                              "gpu_domain_rearrange_find_type_swaps");
    struct ScopedPhaseEnd {
        particle_arena::DevicePhase &ph;
        ~ScopedPhaseEnd() {particle_arena::device_end(ph);}
    } phase_guard{phase};
    const struct particle_data *pp = phase.p;
    uint64_t packed = 0;
    if(!dd_reduce("gpu_domain_type_swap_count", n, KOKKOS_LAMBDA(const int k, uint64_t &acc) {
        if(k < ngas) {
            if(pp[k].Type != 0) {acc += 1ull;}
        } else {
            if(pp[k].Type == 0) {acc += (1ull << 32);}
        }
    }, Kokkos::Sum<uint64_t>(packed))) {return 0;}
    const int n_gas_bad = (int) (packed & 0xFFFFFFFFull);
    const int n_ng_gas  = (int) (packed >> 32);
    *n_gas_bad_out    = n_gas_bad;
    *n_nongas_gas_out = n_ng_gas;
    if(n_gas_bad == 0) {return 1;}
    if(!gas_bad_out || !nongas_gas_out || n_gas_bad > max_swaps || n_ng_gas > max_swaps) {return 2;}

    const size_t total_ints = (size_t) n_gas_bad + (size_t) n_ng_gas;
    const size_t total_bytes = total_ints * sizeof(int);
    int *d_buf = (int *) dd_buf_reserve(g_small, total_bytes, "gpu_domain_small");
    if(!d_buf) {return 0;}
    int *d_gas_bad = d_buf;
    int *d_ng_gas  = d_buf + n_gas_bad;
    char *pin_buf = dd_pin_small_reserve(total_bytes);

    int64_t tot_gb = 0, tot_ng = 0;
    try {
        const DdExec ex;
        Kokkos::parallel_scan("gpu_domain_type_swap_gas", Kokkos::RangePolicy<DdExec>(ex, 0, ngas),
            KOKKOS_LAMBDA(const int i, int64_t &before, const bool last) {
                if(pp[i].Type != 0) {
                    if(last && before < (int64_t) n_gas_bad) {d_gas_bad[before] = i;}
                    before += 1;
                }
            }, tot_gb);
        if(n_ng_gas > 0) {
            const int n_rest = n - ngas;
            Kokkos::parallel_scan("gpu_domain_type_swap_ng", Kokkos::RangePolicy<DdExec>(ex, 0, n_rest),
                KOKKOS_LAMBDA(const int s, int64_t &before, const bool last) {
                    const int j = ngas + s;
                    if(pp[j].Type == 0) {
                        if(last && before < (int64_t) n_ng_gas) {d_ng_gas[before] = j;}
                        before += 1;
                    }
                }, tot_ng);
        }
        if(pin_buf) {
            Kokkos::deep_copy(ex,
                Kokkos::View<unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    reinterpret_cast<unsigned char *>(pin_buf), total_bytes),
                Kokkos::View<const unsigned char *, DdDev, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    reinterpret_cast<const unsigned char *>(d_buf), total_bytes));
        }
        ex.fence("gpu_domain_type_swap_scan");
    } catch(...) {dd_recover(); return 0;}
    if(gizmo_gpu_check_last_error("gpu_domain_type_swap_scan", n)) {return 0;}
    if(tot_gb != (int64_t) n_gas_bad || tot_ng != (int64_t) n_ng_gas) {return 0;}

    if(pin_buf) {
        memcpy(gas_bad_out, pin_buf, (size_t) n_gas_bad * sizeof(int));
        if(n_ng_gas > 0) {memcpy(nongas_gas_out, pin_buf + (size_t) n_gas_bad * sizeof(int), (size_t) n_ng_gas * sizeof(int));}
        return 1;
    }
    if(!gizmo_gpu_copy_from_device_staged(gas_bad_out, d_gas_bad, (size_t) n_gas_bad * sizeof(int))) {return 0;}
    if(n_ng_gas > 0 && !gizmo_gpu_copy_from_device_staged(nongas_gas_out, d_ng_gas, (size_t) n_ng_gas * sizeof(int))) {return 0;}
    return 1;
}


int gpu_domain_rearrange_scan_dead(int n, int ngas, int *first_bad_out,
                                   long long *n_dead_gas_out, long long *n_dead_nongas_out)
{
    if(!first_bad_out || !n_dead_gas_out || !n_dead_nongas_out || !gpu_domain_takes(n)) {return 0;}
    auto phase = particle_arena::device_begin(particle_arena::fields(particle_arena::FG_GEOM), 0,
                                              "gpu_domain_rearrange_scan_dead");
    struct ScopedPhaseEnd {
        particle_arena::DevicePhase &ph;
        ~ScopedPhaseEnd() {particle_arena::device_end(ph);}
    } phase_guard{phase};
    DdDeadScan f;
    f.pp = phase.p;
    f.n = n;
    f.ngas = ngas;
    int64_t v[3] = {(int64_t) n, 0, 0};
    try {
        Kokkos::View<int64_t *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> rv(v, 3);
        Kokkos::parallel_reduce("gpu_domain_rearrange_scan_dead", Kokkos::RangePolicy<DdExec>(0, n), f, rv);
        Kokkos::fence("gpu_domain_rearrange_scan_dead");
    } catch(...) {dd_recover(); return 0;}
    if(gizmo_gpu_check_last_error("gpu_domain_rearrange_scan_dead", n)) {return 0;}
    *first_bad_out     = (v[0] < (int64_t) n) ? (int) v[0] : n;
    *n_dead_gas_out    = (long long) v[1];
    *n_dead_nongas_out = (long long) v[2];
    return 1;
}


int gpu_domain_rearrange_gather_dead(int first_bad, int n, struct GpuDeadMeta *meta_out,
                                     int max_meta, int *n_meta_out)
{
    if(!meta_out || !n_meta_out || first_bad < 0 || first_bad >= n || max_meta <= 0 || !gpu_domain_takes(n)) {return 0;}
    struct GpuDeadMeta *d_meta = (struct GpuDeadMeta *)
        dd_buf_reserve(g_bulk, (size_t) max_meta * sizeof(struct GpuDeadMeta), "gpu_domain_bulk");
    if(!d_meta) {return 0;}
    const struct particle_data *pp = P;
    const int span = n - first_bad;
    int64_t total = 0;
    try {
        Kokkos::parallel_scan("gpu_domain_rearrange_gather_dead", Kokkos::RangePolicy<DdExec>(0, span),
            KOKKOS_LAMBDA(const int s, int64_t &before, const bool last) {
                const int k = first_bad + s;
                const double m = (double) pp[k].Mass;
                if(m <= 0.0 || !isfinite(m)) {
                    if(last && before < (int64_t) max_meta) {
                        struct GpuDeadMeta rec;
                        rec.idx      = k;
                        rec.type     = (short) pp[k].Type;
                        rec.timebin  = (short) pp[k].TimeBin;
#ifdef GALSF_RESOLVEDISM_RECORDS
                        rec.star_idx = pp[k].StarIdx;
#else
                        rec.star_idx = 0;
#endif
                        d_meta[before] = rec;
                    }
                    before += 1;
                }
            }, total);
    } catch(...) {dd_recover(); return 0;}
    if(gizmo_gpu_check_last_error("gpu_domain_rearrange_gather_dead", span) || total != (int64_t) max_meta) {return 0;}
    if(!gizmo_gpu_copy_from_device_staged(meta_out, d_meta, (size_t) total * sizeof(struct GpuDeadMeta))) {return 0;}
    *n_meta_out = (int) total;
    return 1;
}


bool gpu_domain_reset_work_history(int n, float decay)
{
    if(n < 256 || gizmo_gpu_default_space_is_host() || !gizmo_particle_storage_is_device_resident()) {return false;}
    auto *p = P;
    auto *cells = CellP;
    bool ok = false;
    if(decay > 0.0f) {
        ok = dd_for("gpu_domain_reset_work_history", Kokkos::RangePolicy<DdExec>(0, n),
                    KOKKOS_LAMBDA(int i) {domain_decay_work_history_core(i, p, cells, decay);}, n);
    } else {
        ok = dd_for("gpu_domain_reset_work_history", Kokkos::RangePolicy<DdExec>(0, n),
                    KOKKOS_LAMBDA(int i) {domain_clear_work_history_core(i, p, cells);}, n);
    }
    if(!ok) {
        gizmo_request_controlled_stop(7726, "device work history reset failed", __FILE__, __LINE__, __FUNCTION__);
    }
    return true;
}

int gpu_domain_filter_positive_mass(const int *cand, int n_cand, unsigned char *keep_out)
{
    if(n_cand <= 0) {return 1;}
    if(!cand || !keep_out || !gpu_domain_takes(n_cand)) {return 0;}
    const size_t idx_bytes  = (size_t) n_cand * sizeof(int);
    const size_t keep_off   = (idx_bytes + 15ULL) & ~15ULL;
    const size_t total_bytes = keep_off + (size_t) n_cand * sizeof(unsigned char);
    char *d_buf = (char *) dd_buf_reserve(g_small, total_bytes, "gpu_domain_small");
    if(!d_buf) {return 0;}
    int *d_cand = (int *) d_buf;
    unsigned char *d_keep = (unsigned char *) (d_buf + keep_off);
    const size_t keep_bytes = (size_t) n_cand * sizeof(unsigned char);
    char *pin_buf = dd_pin_small_reserve(keep_bytes);
    if(!gizmo_gpu_copy_to_device_staged(d_cand, cand, idx_bytes)) {return 0;}
    const struct particle_data *pp = P;
    try {
        const DdExec ex;
        Kokkos::parallel_for("gpu_domain_filter_positive_mass", Kokkos::RangePolicy<DdExec>(ex, 0, n_cand), KOKKOS_LAMBDA(const int k) {
            d_keep[k] = (pp[d_cand[k]].Mass > 0) ? (unsigned char) 1 : (unsigned char) 0;
        });
        if(pin_buf) {
            Kokkos::deep_copy(ex,
                Kokkos::View<unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    reinterpret_cast<unsigned char *>(pin_buf), keep_bytes),
                Kokkos::View<const unsigned char *, DdDev, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_keep, keep_bytes));
        }
        ex.fence("gpu_domain_filter_positive_mass");
    } catch(...) {dd_recover(); return 0;}
    if(gizmo_gpu_check_last_error("gpu_domain_filter_positive_mass", n_cand) != 0) {return 0;}
    if(pin_buf) {
        memcpy(keep_out, pin_buf, keep_bytes);
        return 1;
    }
    return gizmo_gpu_copy_from_device_staged(keep_out, d_keep, keep_bytes) ? 1 : 0;
}

#ifdef SINK_PARTICLES
int gpu_domain_zero_swallow_id(int n)
{
    if(n <= 0 || !gpu_domain_takes(n)) {return 0;}
    struct particle_data *pp = P;
    if(!dd_for("gpu_domain_zero_swallow_id", Kokkos::RangePolicy<DdExec>(0, n), KOKKOS_LAMBDA(const int i) {
        pp[i].SwallowID = 0;
    }, n)) {return 0;}
    return 1;
}
#endif


int gpu_domain_filter_active_gas(const int *cand, int n_cand, int *gas_out, int *n_gas_out, bool *all_gas_eligible)
{
    if(!n_gas_out) {return 0;}
    *n_gas_out = 0;
    *all_gas_eligible = true;
    if(n_cand <= 0) {return 1;}
    if(!cand || !gas_out) {return 0;}
    if(!gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_default_space_is_host()
       || gizmo_gpu_memory_is_host_coherent()
       || (n_cand < 256 && !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, n_cand))) {
        return 0;
    }
    const size_t idx_bytes   = (size_t) n_cand * sizeof(int);
    const size_t out_off     = (idx_bytes + 15ULL) & ~15ULL;
    const size_t flag_off    = ((out_off + idx_bytes) + 15ULL) & ~15ULL;
    const size_t total_bytes = flag_off + (size_t) n_cand * sizeof(unsigned char);
    char *d_buf = (char *) dd_buf_reserve(g_small, total_bytes, "gpu_domain_small");
    if(!d_buf) {return 0;}
    int           *d_cand  = (int *)           d_buf;
    int           *d_out   = (int *)           (d_buf + out_off);
    unsigned char *d_flags = (unsigned char *) (d_buf + flag_off);
    if(!gizmo_gpu_copy_to_device_staged(d_cand, cand, idx_bytes)) {return 0;}
    const struct particle_data *pp = P;
    if(!dd_for("gpu_domain_filter_active_gas_eval", Kokkos::RangePolicy<DdExec>(0, n_cand), KOKKOS_LAMBDA(const int k) {
        const int ii = d_cand[k];
        d_flags[k] = pp[ii].Type == 0 ? (pp[ii].Mass > 0 ? 1 : 2) : 0;
    }, n_cand)) {return 0;}
    uint64_t total = 0;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        Kokkos::parallel_scan("gpu_domain_filter_active_gas_scan", Kokkos::RangePolicy<DdExec>(0, n_cand),
            KOKKOS_LAMBDA(const int k, uint64_t &update, const bool final_pass) {
                const unsigned char flag = d_flags[k];
                if(final_pass && flag == 1) {d_out[(uint32_t)update] = d_cand[k];}
                update += flag == 2 ? (1ULL << 32) : (uint64_t)flag;
            }, total);
    } catch(...) {dd_recover(); return 0;}
    const uint32_t kept = (uint32_t)total;
    if(gizmo_gpu_check_last_error("gpu_domain_filter_active_gas_scan", n_cand) || kept > (uint32_t)n_cand) {return 0;}
    if(kept > 0 && !gizmo_gpu_copy_from_device_staged(gas_out, d_out, (size_t)kept * sizeof(int))) {return 0;}
    *n_gas_out = (int)kept;
    *all_gas_eligible = (total >> 32) == 0;
    return 1;
}


struct DdWakeupPair {
    int g;
    int w;
    int home_idx;
};

struct DdHomeWakeup {
    int idx;
    int val;
};

static constexpr int kWakeupExtractInlineCap = 256;
static constexpr size_t kWakeupExtractHdrBytes = 16ULL;
static constexpr size_t kWakeupExtractInlineBytes =
    kWakeupExtractHdrBytes + (size_t) kWakeupExtractInlineCap * sizeof(struct DdWakeupPair);
static char *g_pin_wakeup_extract = nullptr;
static bool g_pin_wakeup_extract_failed = false;

static constexpr int kHomeWakeupPinCap = 4096;
static struct DdHomeWakeup *g_pin_home_wakeups = nullptr;
static int g_pin_home_wakeups_cap = 0;
static bool g_pin_home_wakeups_failed = false;
static std::vector<struct DdHomeWakeup> g_host_home_wakeups;

int gpu_domain_extract_ghost_wakeups_into(int num_local, int num_ghosts, const int *d_home_idx, int want_home,
                                          gpu_wakeup_reserve_fn reserve_fn, void *reserve_ctx, int *out_count)
{
    if(!reserve_fn || !out_count) {return 0;}
    *out_count = 0;
    if(num_ghosts <= 0) {return 1;}
    if(!gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_default_space_is_host()
       || gizmo_gpu_memory_is_host_coherent()
       || num_ghosts < 1024) {
        return 0;
    }
    /* Single-pass fused GPU extraction: [count (int) | DdWakeupPair[cap]].
     * Copy the header plus an inline prefix into a small persistent pinned buffer
     * behind a single stream fence so the common <=256-record case needs neither
     * a second D2H transfer nor a second fence. */
    const int init_cap = (num_ghosts < 16384) ? num_ghosts : 16384;
    const size_t hdr_bytes = kWakeupExtractHdrBytes;
    const size_t need_bytes = hdr_bytes + (size_t) init_cap * sizeof(struct DdWakeupPair);
    char *d_buf = (char *) dd_buf_reserve(g_small, need_bytes, "gpu_domain_small");
    if(!d_buf) {return 0;}
    if(!g_pin_wakeup_extract && !g_pin_wakeup_extract_failed) {
        g_pin_wakeup_extract = (char *) gizmo_gpu_alloc_pinned_host(kWakeupExtractInlineBytes, "gpu_domain_wakeup_pin");
        if(!g_pin_wakeup_extract) {g_pin_wakeup_extract_failed = true;}
    }
    const int inline_cap = g_pin_wakeup_extract
        ? ((init_cap < kWakeupExtractInlineCap) ? init_cap : kWakeupExtractInlineCap)
        : 0;
    int *d_cnt = (int *) d_buf;
    struct DdWakeupPair *d_pairs = (struct DdWakeupPair *) (d_buf + hdr_bytes);
    const struct particle_data *pp = P;
    const int nl = num_local;
    const int cap = init_cap;
    const int *d_hi = (want_home && d_home_idx) ? d_home_idx : nullptr;
    int h_cnt = 0;
    try {
        Kokkos::DefaultExecutionSpace ex;
        Kokkos::deep_copy(ex, Kokkos::View<int, DdDev, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cnt), 0);
        Kokkos::parallel_for("gpu_domain_wakeup_extract",
            Kokkos::RangePolicy<DdExec>(ex, 0, num_ghosts),
            KOKKOS_LAMBDA(const int g) {
                const int w = pp[nl + g].wakeup;
                if(w > 0) {
                    const int slot = Kokkos::atomic_fetch_add(d_cnt, 1);
                    if(slot < cap) {
                        d_pairs[slot].g = g;
                        d_pairs[slot].w = w;
                        d_pairs[slot].home_idx = d_hi ? d_hi[g] : -1;
                    }
                }
            });
        if(inline_cap > 0) {
            const size_t copy_bytes = hdr_bytes + (size_t) inline_cap * sizeof(struct DdWakeupPair);
            Kokkos::deep_copy(ex,
                Kokkos::View<char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_pin_wakeup_extract, copy_bytes),
                Kokkos::View<const char *, DdDev, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_buf, copy_bytes));
            ex.fence("gpu_domain_wakeup_extract");
            memcpy(&h_cnt, g_pin_wakeup_extract, sizeof(int));
        } else {
            Kokkos::deep_copy(ex,
                Kokkos::View<int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&h_cnt),
                Kokkos::View<const int, DdDev, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cnt));
            ex.fence("gpu_domain_wakeup_extract");
        }
    } catch(...) {dd_recover(); return 0;}
    if(gizmo_gpu_check_last_error("gpu_domain_wakeup_extract", num_ghosts) || h_cnt < 0 || h_cnt > num_ghosts) {return 0;}
    if(h_cnt == 0) {return 1;}

    if(h_cnt <= inline_cap) {
        int *dst_g = nullptr, *dst_w = nullptr, *dst_home = nullptr;
        if(!reserve_fn(reserve_ctx, h_cnt, d_hi != nullptr ? 1 : 0, &dst_g, &dst_w, &dst_home)) {return 0;}
        const struct DdWakeupPair *pin_pairs = reinterpret_cast<const struct DdWakeupPair *>(g_pin_wakeup_extract + hdr_bytes);
        for(int k = 0; k < h_cnt; k++) {
            dst_g[k] = pin_pairs[k].g;
            dst_w[k] = pin_pairs[k].w;
            if(dst_home) {dst_home[k] = pin_pairs[k].home_idx;}
        }
        *out_count = h_cnt;
        return 1;
    }

    if(h_cnt > cap) {
        const size_t full_bytes = hdr_bytes + (size_t) h_cnt * sizeof(struct DdWakeupPair);
        d_buf = (char *) dd_buf_reserve(g_small, full_bytes, "gpu_domain_small");
        if(!d_buf) {return 0;}
        d_cnt = (int *) d_buf;
        d_pairs = (struct DdWakeupPair *) (d_buf + hdr_bytes);
        const int cap2 = h_cnt;
        try {
            Kokkos::DefaultExecutionSpace ex;
            Kokkos::deep_copy(ex, Kokkos::View<int, DdDev, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cnt), 0);
            Kokkos::parallel_for("gpu_domain_wakeup_extract_full",
                Kokkos::RangePolicy<DdExec>(ex, 0, num_ghosts),
                KOKKOS_LAMBDA(const int g) {
                    const int w = pp[nl + g].wakeup;
                    if(w > 0) {
                        const int slot = Kokkos::atomic_fetch_add(d_cnt, 1);
                        if(slot < cap2) {
                            d_pairs[slot].g = g;
                            d_pairs[slot].w = w;
                            d_pairs[slot].home_idx = d_hi ? d_hi[g] : -1;
                        }
                    }
                });
            ex.fence("gpu_domain_wakeup_extract_full");
        } catch(...) {dd_recover(); return 0;}
        if(gizmo_gpu_check_last_error("gpu_domain_wakeup_extract_full", num_ghosts)) {return 0;}
    }

    const size_t pair_bytes = (size_t) h_cnt * sizeof(struct DdWakeupPair);
    struct DdWakeupPair *h_pairs = (struct DdWakeupPair *) malloc(pair_bytes);
    if(!h_pairs) {return 0;}
    if(!gizmo_gpu_copy_from_device_staged(h_pairs, d_pairs, pair_bytes)) {
        free(h_pairs);
        return 0;
    }
    int *dst_g = nullptr, *dst_w = nullptr, *dst_home = nullptr;
    if(!reserve_fn(reserve_ctx, h_cnt, d_hi != nullptr ? 1 : 0, &dst_g, &dst_w, &dst_home)) {
        free(h_pairs);
        return 0;
    }
    for(int k = 0; k < h_cnt; k++) {
        dst_g[k] = h_pairs[k].g;
        dst_w[k] = h_pairs[k].w;
        if(dst_home) {dst_home[k] = h_pairs[k].home_idx;}
    }
    free(h_pairs);
    *out_count = h_cnt;
    return 1;
}

int gpu_domain_extract_ghost_wakeups(int num_local, int num_ghosts, int **out_g, int **out_w, int *out_count,
                                     const int *d_home_idx, int **out_home)
{
    if(!out_g || !out_w || !out_count) {return 0;}
    *out_g = NULL; *out_w = NULL; *out_count = 0;
    if(out_home) {*out_home = NULL;}
    struct MallocWakeupOut {
        int *g = nullptr;
        int *w = nullptr;
        int *home = nullptr;
    } mout;
    auto reserve_malloc = [](void *ctx, int count, int need_home, int **g_out, int **w_out, int **home_out) -> int {
        auto *m = static_cast<MallocWakeupOut *>(ctx);
        m->g = (int *) malloc((size_t) count * sizeof(int));
        m->w = m->g ? (int *) malloc((size_t) count * sizeof(int)) : nullptr;
        m->home = (m->w && need_home) ? (int *) malloc((size_t) count * sizeof(int)) : nullptr;
        if(!m->w || (need_home && !m->home)) {
            free(m->home); free(m->w); free(m->g);
            m->g = m->w = m->home = nullptr;
            return 0;
        }
        *g_out = m->g; *w_out = m->w; *home_out = m->home;
        return 1;
    };
    int cnt = 0;
    if(!gpu_domain_extract_ghost_wakeups_into(num_local, num_ghosts, d_home_idx, out_home != nullptr ? 1 : 0,
                                              reserve_malloc, &mout, &cnt)) {
        free(mout.home); free(mout.w); free(mout.g);
        return 0;
    }
    *out_g = mout.g; *out_w = mout.w; *out_count = cnt;
    if(out_home) {*out_home = mout.home;}
    return 1;
}


int gpu_domain_apply_home_wakeups(const int *home_idx, const int *val, int n)
{
    if(n <= 0) {return 1;}
    if(!home_idx || !val) {return 0;}
    if(!gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_default_space_is_host()
       || gizmo_gpu_memory_is_host_coherent()) {
        return 0;
    }
    const size_t total_bytes = (size_t) n * sizeof(struct DdHomeWakeup);
    struct DdHomeWakeup *d_hw = (struct DdHomeWakeup *) dd_buf_reserve(g_small, total_bytes, "gpu_domain_small");
    if(!d_hw) {return 0;}
    struct particle_data *pp = P;

    /* Common small/medium home-wakeup apply: pack into a bounded persistent pinned
     * buffer and run one async H2D + one kernel + one default-stream fence (1 fence
     * instead of 2 staged-copy fences + 1 global Kokkos::fence). All producers and
     * consumers of home P[].wakeup execute on the default Kokkos stream or on the
     * host after this fence (ghost-slot async zero is drained prior to wakeup
     * writeback), so fencing the default stream instance is sufficient. */
    bool staged_async = false;
    if(n <= kHomeWakeupPinCap && !g_pin_home_wakeups_failed) {
        if(n > g_pin_home_wakeups_cap) {
            int new_cap = (g_pin_home_wakeups_cap > 0) ? g_pin_home_wakeups_cap : 256;
            while(new_cap < n && new_cap < kHomeWakeupPinCap) {new_cap *= 2;}
            if(new_cap > kHomeWakeupPinCap) {new_cap = kHomeWakeupPinCap;}
            struct DdHomeWakeup *nb = (struct DdHomeWakeup *) gizmo_gpu_alloc_pinned_host(
                (size_t) new_cap * sizeof(struct DdHomeWakeup), "gpu_domain_home_wakeup_pin");
            if(nb) {
                if(g_pin_home_wakeups) {gizmo_gpu_free_pinned_host(g_pin_home_wakeups);}
                g_pin_home_wakeups = nb;
                g_pin_home_wakeups_cap = new_cap;
            } else {
                g_pin_home_wakeups_failed = true;
            }
        }
        if(g_pin_home_wakeups && n <= g_pin_home_wakeups_cap) {
            for(int k = 0; k < n; k++) {
                g_pin_home_wakeups[k].idx = home_idx[k];
                g_pin_home_wakeups[k].val = val[k];
            }
            staged_async = true;
        }
    }
    if(!staged_async) {
        try {
            g_host_home_wakeups.resize((size_t) n);
        } catch(const std::bad_alloc &) {
            return 0;
        }
        for(int k = 0; k < n; k++) {
            g_host_home_wakeups[(size_t) k] = {home_idx[k], val[k]};
        }
        if(!gizmo_gpu_copy_to_device_staged(d_hw, g_host_home_wakeups.data(), total_bytes)) {
            return 0;
        }
    }
    const WakeupDirtyDeviceView kWakeupDirty = wakeup_sidecar_device_view();
    particle_arena::DevicePhase wake_phase =
        particle_arena::device_begin(0, particle_arena::fields(particle_arena::FG_TIMEBIN), "gpu_domain_apply_home_wakeups");
    bool launched = false;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        Kokkos::DefaultExecutionSpace ex;
        if(staged_async) {
            Kokkos::deep_copy(ex,
                Kokkos::View<struct DdHomeWakeup *, DdDev, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_hw, (size_t) n),
                Kokkos::View<const struct DdHomeWakeup *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_pin_home_wakeups, (size_t) n));
        }
        launched = true;
        Kokkos::parallel_for("gpu_domain_apply_home_wakeups",
            Kokkos::RangePolicy<DdExec>(ex, 0, n),
            KOKKOS_LAMBDA(const int k) {
                const struct DdHomeWakeup hw = d_hw[k];
                Kokkos::atomic_max(&pp[hw.idx].wakeup, hw.val);
                wakeup_sidecar_mark_device(kWakeupDirty, hw.idx);
            });
        ex.fence("gpu_domain_apply_home_wakeups");
    } catch(...) {
        dd_recover();
        if(launched) {particle_arena::device_end(wake_phase);}
        else {particle_arena::device_cancel(wake_phase);}
        return 0;
    }
    particle_arena::device_end(wake_phase);
    return gizmo_gpu_check_last_error("gpu_domain_apply_home_wakeups", n) == 0 ? 1 : 0;
}


int gpu_domain_move_range(int dst_start, int src_start, int n, bool direct)
{
    if(n <= 0 || dst_start == src_start) {return 1;}
    const long long gap = (long long) dst_start - (long long) src_start;
    if((gap < 0 ? -gap : gap) < (long long) n || (!direct && !gpu_domain_takes(NumPart))) {return 0;}
    struct particle_data *pp = P;
    return dd_gather_records("gpu_domain_move_range", pp + dst_start, (const struct particle_data *) (pp + src_start), (int64_t) n,
                             (const unsigned long long *) nullptr) ? 1 : 0;
}


/* ---------------------------------------------------------------------------------------------------------------
 * Peano-key ordering on the device (gpu_domain_sort.h).
 *
 * A stable LSD radix sort over the 128-bit key in 4-bit digits, the tiled pass of mode_d_stable_radix
 * (mesh/mode_d_export.h): per tile of consecutive records a 16-bucket count, one digit-major exclusive scan, and an
 * in-order placement.  Records start in slot order and every pass is stable, so the result is (key, slot) order --
 * a total order, hence the one the host comparator gives.  A digit on which every key agrees is skipped: its stable
 * pass is the identity.  Nothing waits for the host between passes.
 * ------------------------------------------------------------------------------------------------------------- */
namespace {

struct DdKeySlot {uint64_t hi; uint64_t lo; uint32_t slot; uint32_t pad;};

static DdBuf g_sort;      /* two record buffers, the histogram, and the sorted output: released by each call */
static DdBuf g_perm;      /* the reorder's gather order (4 B/slot), which outlives the radix buffers: released by each call */
static DdBuf g_reorder;   /* out-of-place record scratch of the reorder: released by each call */

KOKKOS_INLINE_FUNCTION void dd_key_split(const peanokey k, uint64_t &hi, uint64_t &lo)
{
#if (BITS_PER_DIMENSION <= 21)
    hi = 0; lo = (uint64_t) k;
#else
    hi = (uint64_t) (((unsigned __int128) k) >> 64); lo = (uint64_t) k;
#endif
}

#if !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_CUDA)
/* Bits on which two keys differ: (OR k) & (OR ~k), per half. */
struct DdKeyVary
{
    using value_type = uint64_t[];
    const unsigned value_count = 4;
    const DdKeySlot *r;
    KOKKOS_INLINE_FUNCTION void operator()(const int j, value_type v) const
    {
        v[0] |= r[j].hi; v[1] |= r[j].lo; v[2] |= ~r[j].hi; v[3] |= ~r[j].lo;
    }
    KOKKOS_INLINE_FUNCTION void join(value_type dst, const value_type src) const {for(int k = 0; k < 4; k++) {dst[k] |= src[k];}}
    KOKKOS_INLINE_FUNCTION void init(value_type v) const {for(int k = 0; k < 4; k++) {v[k] = 0;}}
};
#endif

static size_t dd_align256(size_t b) {return (b + 255) & ~(size_t) 255;}

/* Sort slots [slot0, slot0 + n) by (key, slot).  keys_dev: n device keys, or NULL to stage keys_host into a
 * dedicated non-aliasing region of g_sort.  extra_bytes: room the caller wants after the sort scratch
 * (256-byte aligned, returned in *extra).  Returns the sorted records, or NULL with nothing written outside g_sort. */
static DdKeySlot *dd_sort_key_slots(const peanokey *keys_dev, const peanokey *keys_host, int slot0, int n,
                                    size_t extra_bytes, DdKeySlot **spare, void **extra)
{
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    if(n <= 0 || (!keys_dev && !keys_host)) {return nullptr;}
    DdExec exec;
#if defined(KOKKOS_ENABLE_HIP)
    hipStream_t stream = exec.hip_stream();
    size_t temp_bytes = 0;
    {
        rocprim::double_buffer<uint64_t> qk(nullptr, nullptr);
        rocprim::double_buffer<uint32_t> qv(nullptr, nullptr);
        if(rocprim::radix_sort_pairs(nullptr, temp_bytes, qk, qv, (unsigned int) n, 0, 64, stream) != hipSuccess) {
            dd_recover();
            return nullptr;
        }
    }
#else
    cudaStream_t stream = exec.cuda_stream();
    size_t temp_bytes = 0;
    {
        cub::DoubleBuffer<uint64_t> qk(nullptr, nullptr);
        cub::DoubleBuffer<uint32_t> qv(nullptr, nullptr);
        if(cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, qk, qv, n, 0, 64, stream) != cudaSuccess) {
            dd_recover();
            return nullptr;
        }
    }
#endif
    const size_t rec_b    = dd_align256((size_t) n * sizeof(DdKeySlot));
    const size_t staged_b = keys_dev ? 0 : dd_align256((size_t) n * sizeof(peanokey));
    const size_t k64_b    = dd_align256((size_t) n * sizeof(uint64_t));
    const size_t v32_b    = dd_align256((size_t) n * sizeof(uint32_t));
    const size_t tmp_b    = dd_align256(temp_bytes > 0 ? temp_bytes : 256u);
    const size_t total_b  = rec_b + staged_b + 2u * k64_b + 2u * v32_b + tmp_b + extra_bytes;
    char *base = (char *) dd_buf_reserve(g_sort, total_b, "gpu_domain_sort");
    if(!base) {return nullptr;}

    size_t off = 0;
    DdKeySlot *out = (DdKeySlot *) (base + off); off += rec_b;
    peanokey *staged = staged_b ? (peanokey *) (base + off) : nullptr; off += staged_b;
    uint64_t *k0 = (uint64_t *) (base + off); off += k64_b;
    uint64_t *k1 = (uint64_t *) (base + off); off += k64_b;
    uint32_t *v0 = (uint32_t *) (base + off); off += v32_b;
    uint32_t *v1 = (uint32_t *) (base + off); off += v32_b;
    void *d_temp = (void *) (base + off); off += tmp_b;
    *extra = (void *) (base + off);
    *spare = nullptr;

    if(!keys_dev) {
        if(!gizmo_gpu_copy_to_device_staged(staged, keys_host + slot0, (size_t) n * sizeof(peanokey))) {return nullptr;}
        keys_dev = staged;
    }
    const peanokey *kd = keys_dev;

    auto run_radix64 = [&](uint64_t *ki, uint64_t *ko, uint32_t *vi, uint32_t *vo,
                           uint64_t *&k_cur, uint32_t *&v_cur) -> bool {
#if defined(KOKKOS_ENABLE_HIP)
        rocprim::double_buffer<uint64_t> dk(ki, ko);
        rocprim::double_buffer<uint32_t> dv(vi, vo);
        size_t tb = temp_bytes;
        if(rocprim::radix_sort_pairs(d_temp, tb, dk, dv, (unsigned int) n, 0, 64, stream) != hipSuccess) {
            dd_recover();
            return false;
        }
        k_cur = dk.current();
        v_cur = dv.current();
        return true;
#else
        cub::DoubleBuffer<uint64_t> dk(ki, ko);
        cub::DoubleBuffer<uint32_t> dv(vi, vo);
        size_t tb = temp_bytes;
        if(cub::DeviceRadixSort::SortPairs(d_temp, tb, dk, dv, n, 0, 64, stream) != cudaSuccess) {
            dd_recover();
            return false;
        }
        k_cur = dk.Current();
        v_cur = dv.Current();
        return true;
#endif
    };

#if (BITS_PER_DIMENSION <= 21)
    if(!dd_for_async("gpu_domain_sort_fill64", Kokkos::RangePolicy<DdExec>(exec, 0, n), KOKKOS_LAMBDA(const int j) {
        uint64_t hi = 0, lo = 0;
        dd_key_split(kd[j], hi, lo);
        k0[j] = lo;
        v0[j] = (uint32_t) (slot0 + j);
    })) {return nullptr;}
    uint64_t *k_res = nullptr;
    uint32_t *v_res = nullptr;
    if(!run_radix64(k0, k1, v0, v1, k_res, v_res)) {return nullptr;}
    const uint64_t *kr = k_res;
    const uint32_t *vr = v_res;
    if(!dd_for_async("gpu_domain_sort_pack64", Kokkos::RangePolicy<DdExec>(exec, 0, n), KOKKOS_LAMBDA(const int j) {
        DdKeySlot r;
        r.hi = 0; r.lo = kr[j]; r.slot = vr[j]; r.pad = 0;
        out[j] = r;
    })) {return nullptr;}
#else
    /* 128-bit keys: two stable LSD 64-bit radix passes (lo then hi) preserve ascending (hi, lo, slot). */
    if(!dd_for_async("gpu_domain_sort_fill_lo", Kokkos::RangePolicy<DdExec>(exec, 0, n), KOKKOS_LAMBDA(const int j) {
        uint64_t hi = 0, lo = 0;
        dd_key_split(kd[j], hi, lo);
        k0[j] = lo;
        v0[j] = (uint32_t) j;
    })) {return nullptr;}
    uint64_t *k_mid = nullptr;
    uint32_t *v_mid = nullptr;
    if(!run_radix64(k0, k1, v0, v1, k_mid, v_mid)) {return nullptr;}
    uint64_t *k_hi_in  = (k_mid == k0) ? k1 : k0;
    uint64_t *k_hi_alt = (k_hi_in == k0) ? k1 : k0;
    uint32_t *v_hi_alt = (v_mid == v0) ? v1 : v0;
    const uint32_t *vm = v_mid;
    if(!dd_for_async("gpu_domain_sort_gather_hi", Kokkos::RangePolicy<DdExec>(exec, 0, n), KOKKOS_LAMBDA(const int j) {
        uint64_t hi = 0, lo = 0;
        dd_key_split(kd[vm[j]], hi, lo);
        k_hi_in[j] = hi;
    })) {return nullptr;}
    uint64_t *k_hi_res = nullptr;
    uint32_t *v_hi_res = nullptr;
    if(!run_radix64(k_hi_in, k_hi_alt, v_mid, v_hi_alt, k_hi_res, v_hi_res)) {return nullptr;}
    const uint64_t *khr = k_hi_res;
    const uint32_t *vhr = v_hi_res;
    if(!dd_for_async("gpu_domain_sort_pack128", Kokkos::RangePolicy<DdExec>(exec, 0, n), KOKKOS_LAMBDA(const int j) {
        const uint32_t idx = vhr[j];
        uint64_t hi = 0, lo = 0;
        dd_key_split(kd[idx], hi, lo);
        DdKeySlot r;
        r.hi = khr[j]; r.lo = lo; r.slot = (uint32_t) (slot0 + (int) idx); r.pad = 0;
        out[j] = r;
    })) {return nullptr;}
#endif
    return out;
#else
    const int tile = (n >= 65536) ? 256 : 64;
    const int n_tiles = 1 + (n - 1) / tile;
    if(n_tiles > INT_MAX / 16) {return nullptr;}
    const int n_hist = 16 * n_tiles;
    const size_t rec_b = dd_align256((size_t) n * sizeof(DdKeySlot));
    const size_t hist_b = dd_align256((size_t) n_hist * sizeof(int));
    char *base = (char *) dd_buf_reserve(g_sort, 2 * rec_b + hist_b + extra_bytes, "gpu_domain_sort");
    if(!base) {return nullptr;}
    DdKeySlot *a = (DdKeySlot *) base, *b = (DdKeySlot *) (base + rec_b);
    int *hist = (int *) (base + 2 * rec_b);
    *extra = (void *) (base + 2 * rec_b + hist_b);
    if(!keys_dev) {   /* the spare buffer holds the staged keys until the first pass overwrites it, in stream order */
        if(!keys_host || !gizmo_gpu_copy_to_device_staged(b, keys_host + slot0, (size_t) n * sizeof(peanokey))) {return nullptr;}
        keys_dev = (const peanokey *) b;
    }
    const peanokey *kd = keys_dev;
    if(!dd_for_async("gpu_domain_sort_fill", Kokkos::RangePolicy<DdExec>(0, n), KOKKOS_LAMBDA(const int j) {
        DdKeySlot r;
        dd_key_split(kd[j], r.hi, r.lo);
        r.slot = (uint32_t) (slot0 + j); r.pad = 0;
        a[j] = r;
    })) {return nullptr;}
    uint64_t v[4] = {0, 0, 0, 0};
    try {
        DdKeyVary f; f.r = a;
        Kokkos::View<uint64_t *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> rv(v, 4);
        Kokkos::parallel_reduce("gpu_domain_sort_vary", Kokkos::RangePolicy<DdExec>(0, n), f, rv);
        Kokkos::fence("gpu_domain_sort_vary");
    } catch(...) {dd_recover(); return nullptr;}
    if(gizmo_gpu_check_last_error("gpu_domain_sort_vary", n)) {return nullptr;}
    const uint64_t vary_hi = v[0] & v[2], vary_lo = v[1] & v[3];
    try {
        for(int shift = 0; shift < 128; shift += 4) {
            const bool use_hi = (shift >= 64);
            const int sh = shift & 63;
            if((((use_hi ? vary_hi : vary_lo) >> sh) & 15u) == 0) {continue;}
            const DdKeySlot *src = a;
            DdKeySlot *dst = b;
            Kokkos::parallel_for("gpu_domain_sort_hist", Kokkos::RangePolicy<DdExec>(0, n_tiles), KOKKOS_LAMBDA(const int t) {
                int cnt[16];
                for(int d = 0; d < 16; d++) {cnt[d] = 0;}
                const int i0 = t * tile, i1 = (n - i0 < tile) ? n : i0 + tile;
                for(int i = i0; i < i1; i++) {cnt[(int) (((use_hi ? src[i].hi : src[i].lo) >> sh) & 15u)]++;}
                for(int d = 0; d < 16; d++) {hist[d * n_tiles + t] = cnt[d];}
            });
            Kokkos::parallel_scan("gpu_domain_sort_scan", Kokkos::RangePolicy<DdExec>(0, n_hist), KOKKOS_LAMBDA(const int k, int &before, const bool last) {
                const int c = hist[k];
                if(last) {hist[k] = before;}
                before += c;
            });
            Kokkos::parallel_for("gpu_domain_sort_place", Kokkos::RangePolicy<DdExec>(0, n_tiles), KOKKOS_LAMBDA(const int t) {
                int off[16];
                for(int d = 0; d < 16; d++) {off[d] = hist[d * n_tiles + t];}
                const int i0 = t * tile, i1 = (n - i0 < tile) ? n : i0 + tile;
                for(int i = i0; i < i1; i++) {
                    const DdKeySlot r = src[i];
                    dst[off[(int) (((use_hi ? r.hi : r.lo) >> sh) & 15u)]++] = r;
                }
            });
            b = a; a = dst;
        }
    } catch(...) {dd_recover(); return nullptr;}
    *spare = b;
    return a;
#endif
}

/* Every exit releases the sort scratch: it is O(N) and only lives for one call.  keep_perm frees only the radix
 * buffers.  false = the fence threw: the buffers are kept, since work in flight may still use them. */
static bool dd_sort_release(bool keep_perm = false)
{
    if(g_sort.p || g_perm.p || g_reorder.p) {
        try {Kokkos::fence("gpu_domain_sort_release");}
        catch(...) {return false;}
    }
    dd_buf_free_unfenced(g_sort);
    if(!keep_perm) {dd_buf_free_unfenced(g_perm);}
    dd_buf_free_unfenced(g_reorder);
    return true;
}

#ifndef CHIMES   /* with CHIMES the reorder stays on the host */
/* A device failure in the reorder: the stop is requested before the cleanup fence, which may itself fail. */
static int dd_reorder_fail(const char *why)
{
    gizmo_request_controlled_stop(90032006, why, __FILE__, __LINE__, __FUNCTION__);
    (void) dd_sort_release();
    return -1;
}

/* Device scratch is admitted only while the rank's HBM stays under the per-device ceiling (45/64 of total HBM). */
static bool dd_hbm_admits(size_t bytes)
{
    size_t free_b = 0, total_b = 0;
    if(!gizmo_gpu_device_memory(&free_b, &total_b) || total_b == 0) {return true;}   /* unknown: dd_buf_reserve still checks free room */
    const size_t reserve = std::min<size_t>(19ULL << 30, (total_b / 64ULL) * 19ULL);
    const size_t ceiling = total_b - reserve;
    free_b += gizmo_gpu_device_cache_bytes();
    const size_t used = (total_b > free_b) ? total_b - free_b : 0;
    return used <= ceiling && bytes <= ceiling - used;
}
#endif

} // namespace


int gpu_domain_sort_key_slots(const peanokey *keys_host, int n, int keys_on_device, struct gpu_domain_key_slot *out_host)
{
    if(!out_host || n < 2 || !gpu_domain_takes(n)) {return 0;}
    const peanokey *keys_dev = (keys_on_device && g_keys_n == n && g_keys.p) ? (const peanokey *) g_keys.p : nullptr;
    if(!keys_dev && !keys_host) {return 0;}
    DdKeySlot *spare = nullptr;
    void *extra = nullptr;
    const DdKeySlot *srt = dd_sort_key_slots(keys_dev, keys_host, 0, n, (size_t) n * sizeof(struct gpu_domain_key_slot), &spare, &extra);
    if(!srt) {if(!dd_sort_release()) {dd_recover();} return 0;}
    struct gpu_domain_key_slot *out_dev = (struct gpu_domain_key_slot *) extra;
    int ok = dd_for("gpu_domain_sort_emit", Kokkos::RangePolicy<DdExec>(0, n), KOKKOS_LAMBDA(const int j) {
        struct gpu_domain_key_slot o;
#if (BITS_PER_DIMENSION <= 21)
        o.key = (peanokey) srt[j].lo;
#else
        o.key = (peanokey) ((((unsigned __int128) srt[j].hi) << 64) | (unsigned __int128) srt[j].lo);
#endif
        o.index = (int) srt[j].slot;
        out_dev[j] = o;
    }, n) ? 1 : 0;
    if(ok) {ok = gizmo_gpu_copy_from_device_staged(out_host, out_dev, (size_t) n * sizeof(struct gpu_domain_key_slot)) ? 1 : 0;}
    if(!dd_sort_release()) {dd_recover(); return 0;}   /* a second failed fence is a hard exit in dd_recover */
    return ok;
}


int gpu_domain_peano_reorder(const peanokey *keys_host, int lo, int n, int with_cells, long long *moved_out)
{
    return gpu_domain_peano_reorder_ex(keys_host, lo, n, with_cells, 0, moved_out);
}

int gpu_domain_peano_reorder_ex(const peanokey *keys_host, int lo, int n, int with_cells, int skip_coinc_check, long long *moved_out)
{
#ifdef CHIMES
    (void) keys_host; (void) lo; (void) n; (void) with_cells; (void) skip_coinc_check; (void) moved_out;
    return 0;   /* ChimesGasVars moves with the cells and holds host pointers: the host reorder carries it */
#else
    if(!moved_out || lo < 0 || n < 2 || !gpu_domain_takes(n) || !P || (with_cells && !CellP)) {return 0;}
    const peanokey *keys_dev = nullptr;
    if(!keys_host) {
        if(!g_keys.p || g_keys_n < lo + n) {return 0;}
        /* Subrange offset: dd_sort_key_slots reads kd[j] for slot lo + j. */
        keys_dev = static_cast<const peanokey *>(g_keys.p) + lo;
    }
    *moved_out = 0;
    /* Until the first write-back, P[]/CellP[] are untouched: a decline hands the host path a clean slate -- unless the
     * device cannot even fence, which is a failure. */
    auto decline = [](int r) {return dd_sort_release() ? r : dd_reorder_fail("gpu_domain_peano_reorder: cleanup fence failed");};
    DdKeySlot *spare = nullptr;
    void *extra = nullptr;
    const DdKeySlot *srt = dd_sort_key_slots(keys_dev, keys_host, lo, n, 0, &spare, &extra);
    uint32_t *perm = srt ? (uint32_t *) dd_buf_reserve(g_perm, (size_t) n * sizeof(uint32_t), "gpu_domain_peano_perm") : nullptr;
    if(!perm) {return decline(0);}

    /* The gather order (relative to slot lo), the number of slots that change occupant, and the number of equal
     * adjacent keys, in one pass. */
    uint64_t packed = 0;
    if(!dd_reduce("gpu_domain_peano_order", n, KOKKOS_LAMBDA(const int j, uint64_t &acc) {
        const uint32_t s = srt[j].slot;
        perm[j] = s - (uint32_t) lo;
        if(s != (uint32_t) (lo + j)) {acc += 1ull;}
        if(j > 0 && srt[j].hi == srt[j - 1].hi && srt[j].lo == srt[j - 1].lo) {acc += (1ull << 32);}
    }, Kokkos::Sum<uint64_t>(packed))) {return decline(0);}
    const long long moved = (long long) (packed & 0xFFFFFFFFull), n_equal = (long long) (packed >> 32);
    if(!skip_coinc_check && n_equal > 0) {
        /* Equal 63-bit Peano keys are routine in collapsed cores without particle coincidence.
         * Scan every contiguous equal-key run on device using a conservative 2x upper bound on
         * peano.cc's positions_are_coincident() threshold (COINCIDENT_DETECT_FRACTION = 1e-2);
         * fall back to host only if a run exceeds 64 members or any pair is potentially coincident. */
        const struct particle_data *pp_chk = P;
        Kokkos::Array<double, 6> type_soft;
        for(int t = 0; t < 6; ++t) {type_soft[t] = (double) All.ForceSoftening[t];}
        const double tol_mult = 2.0e-2 * (double) EPSILON_FOR_TREERND_SUBNODE_SPLITTING;
        int coinc_or_long = 0;
        if(!dd_reduce("gpu_domain_peano_coinc", n, KOKKOS_LAMBDA(const int j, int &flag) {
            if(flag) {return;}
            const bool is_head = (j == 0) || (srt[j].hi != srt[j - 1].hi) || (srt[j].lo != srt[j - 1].lo);
            if(!is_head) {return;}
            if(j + 1 >= n || srt[j].hi != srt[j + 1].hi || srt[j].lo != srt[j + 1].lo) {return;}
            int run_end = j + 2;
            while(run_end < n && srt[run_end].hi == srt[j].hi && srt[run_end].lo == srt[j].lo) {
                ++run_end;
                if(run_end - j > 64) {flag |= 1; return;}
            }
            for(int u = j; u < run_end; ++u) {
                const int iu = (int) srt[u].slot;
                const double ux = (double) pp_chk[iu].Pos[0];
                const double uy = (double) pp_chk[iu].Pos[1];
                const double uz = (double) pp_chk[iu].Pos[2];
                const double hu = (double) pp_chk[iu].ForceSoftening;
                const int tu = pp_chk[iu].Type;
                const double su = (tu >= 0 && tu < 6) ? type_soft[tu] : 0.0;
                for(int v = u + 1; v < run_end; ++v) {
                    const int iv = (int) srt[v].slot;
                    const double dx = ux - (double) pp_chk[iv].Pos[0];
                    const double dy = uy - (double) pp_chk[iv].Pos[1];
                    const double dz = uz - (double) pp_chk[iv].Pos[2];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if(r2 == 0.0) {flag |= 1; return;}
                    const double hv = (double) pp_chk[iv].ForceSoftening;
                    const int tv = pp_chk[iv].Type;
                    const double sv = (tv >= 0 && tv < 6) ? type_soft[tv] : 0.0;
                    double s_hi = (hu > hv) ? hu : hv;
                    if(su > s_hi) {s_hi = su;}
                    if(sv > s_hi) {s_hi = sv;}
                    if(!(s_hi > 0.0)) {flag |= 1; return;}
                    const double tol = tol_mult * s_hi;
                    if(!(r2 >= tol * tol)) {flag |= 1; return;}
                }
            }
        }, Kokkos::BOr<int>(coinc_or_long))) {return decline(0);}
        if(coinc_or_long) {return decline(0);}
    }
    if(moved == 0) {return decline(1);}

    /* Only perm[] outlives the sort: the radix buffers are freed before the record scratch is admitted. */
    if(!dd_sort_release(true)) {return dd_reorder_fail("gpu_domain_peano_reorder: cleanup fence failed");}
    const size_t p_b = (size_t) n * sizeof(struct particle_data);
    const size_t c_b = with_cells ? (size_t) n * sizeof(struct gas_cell_data) : 0;
    const size_t scr_b = (p_b > c_b) ? p_b : c_b;
    void *scr = dd_hbm_admits(scr_b) ? dd_buf_reserve(g_reorder, scr_b, "gpu_domain_peano_scratch") : nullptr;
    if(!scr) {return decline(0);}

    /* Gathers read P[]/CellP[] only; the write-backs are the first launches that change them. */
    struct particle_data *pp = P + lo;
    struct gas_cell_data *cp = with_cells ? CellP + lo : nullptr;
    const uint32_t *ord = perm;
    if(!dd_gather_records_async("gpu_domain_peano_gather_p", (struct particle_data *) scr, (const struct particle_data *) pp, (int64_t) n, ord))
        {return decline(0);}
    int ok = dd_gather_records_async("gpu_domain_peano_put_p", pp, (const struct particle_data *) scr, (int64_t) n, (const uint32_t *) nullptr);
    if(ok && with_cells) {
        ok = dd_gather_records_async("gpu_domain_peano_gather_c", (struct gas_cell_data *) scr, (const struct gas_cell_data *) cp, (int64_t) n, ord)
          && dd_gather_records_async("gpu_domain_peano_put_c", cp, (const struct gas_cell_data *) scr, (int64_t) n, (const uint32_t *) nullptr);
    }
    if(ok) {ok = dd_fence("gpu_domain_peano_reorder", n);}
    if(!ok || !dd_sort_release()) {return dd_reorder_fail("gpu_domain_peano_reorder failed after the records began to move");}
    *moved_out = moved;
    return 1;
#endif
}


int gpu_domain_peano_check_first_ordering(int n_gas, int n_tot)
{
#ifdef CHIMES
    (void) n_gas; (void) n_tot;
    return 0;
#else
    if(n_tot < 2) {return 1;}
    if(n_gas < 0 || n_gas > n_tot || !P || !gpu_domain_takes(n_tot)) {return 0;}
    peanokey *keys = (peanokey *) dd_buf_reserve(g_sort, (size_t) n_tot * sizeof(peanokey), "gpu_domain_first_ord_keys");
    if(!keys) {return 0;}
    auto done = [](int r) {return dd_sort_release() ? r : 0;};
    const struct particle_data *pp = P;
    const double c0 = DomainCorner[0], c1 = DomainCorner[1], c2 = DomainCorner[2], len = DomainLen;
    if(!dd_for_async("gpu_domain_first_ord_keys", Kokkos::RangePolicy<DdExec>(0, n_tot), KOKKOS_LAMBDA(const int i) {
        uint64_t c[3];
        domain_key_integer_coordinates(pp[i].Pos[0], pp[i].Pos[1], pp[i].Pos[2], c0, c1, c2, len, BITS_PER_DIMENSION, c);
        Morton128 m;
        keys[i] = gpu_peano_and_morton_key(c[0], c[1], c[2], BITS_PER_DIMENSION, &m);
    })) {return done(0);}

    Kokkos::Array<double, 6> type_soft;
    for(int t = 0; t < 6; ++t) {type_soft[t] = (double) All.ForceSoftening[t];}
    int flagged = 0;
    if(!dd_reduce("gpu_domain_first_ord_coinc", n_tot, KOKKOS_LAMBDA(const int i, int &flag) {
        if(flag) {return;}
        const int is_gas = (i < n_gas) ? 1 : 0;
        const int blo = is_gas ? 0 : n_gas;
        const int bhi = is_gas ? n_gas : n_tot;
        if(i > blo && keys[i] < keys[i - 1]) {flag |= 1; return;}
        if(i > blo && keys[i] == keys[i - 1]) {return;}   /* handled by run head */

        const peanokey k = keys[i];
        int run_end = i + 1;
        while(run_end < bhi && keys[run_end] == k) {
            ++run_end;
            if(run_end - i > COINCIDENT_RUN_MAX) {flag |= 1; return;}
        }

        int members[COINCIDENT_RUN_MAX];
        int nm = 0;
        if(is_gas) {
            for(int u = i; u < run_end; ++u) {members[nm++] = u;}
            if(n_gas < n_tot) {
                int lo = n_gas, hi = n_tot;
                while(lo < hi) {
                    const int mid = lo + (hi - lo) / 2;
                    if(keys[mid] < k) {lo = mid + 1;} else {hi = mid;}
                }
                while(lo < n_tot && keys[lo] == k) {
                    if(nm >= COINCIDENT_RUN_MAX) {flag |= 1; return;}
                    members[nm++] = lo++;
                }
            }
        } else {
            if(n_gas > 0) {
                int lo = 0, hi = n_gas;
                while(lo < hi) {
                    const int mid = lo + (hi - lo) / 2;
                    if(keys[mid] < k) {lo = mid + 1;} else {hi = mid;}
                }
                if(lo < n_gas && keys[lo] == k) {return;}   /* merged run already checked by gas head */
            }
            for(int u = i; u < run_end; ++u) {members[nm++] = u;}
        }
        if(nm < 2) {return;}
        for(int u = 0; u < nm; ++u) {
            const int iu = members[u];
            const int u_lo = (iu < n_gas) ? 0 : n_gas;
            const int u_hi = (iu < n_gas) ? n_gas : n_tot;
            for(int v = u + 1; v < nm; ++v) {
                if(peano_positions_are_coincident(pp, iu, members[v], u_lo, u_hi, type_soft.data())) {
                    flag |= 1;
                    return;
                }
            }
        }
    }, Kokkos::BOr<int>(flagged))) {return done(0);}
    return done(flagged ? 0 : 1);
#endif
}


static void dd_release_pinned_host_buffers(void)
{
    if(g_pin_send_part) {gizmo_gpu_free_pinned_host(g_pin_send_part); g_pin_send_part = nullptr; g_pin_send_part_cap = 0;}
    if(g_pin_send_gas) {gizmo_gpu_free_pinned_host(g_pin_send_gas); g_pin_send_gas = nullptr; g_pin_send_gas_cap = 0;}
    if(g_pin_wakeup_extract) {gizmo_gpu_free_pinned_host(g_pin_wakeup_extract); g_pin_wakeup_extract = nullptr;}
    g_pin_wakeup_extract_failed = false;
    if(g_pin_home_wakeups) {gizmo_gpu_free_pinned_host(g_pin_home_wakeups); g_pin_home_wakeups = nullptr; g_pin_home_wakeups_cap = 0;}
    g_pin_home_wakeups_failed = false;
    if(g_pin_small_d2h) {gizmo_gpu_free_pinned_host(g_pin_small_d2h); g_pin_small_d2h = nullptr; g_pin_small_d2h_cap = 0;}
    std::vector<struct DdHomeWakeup>().swap(g_host_home_wakeups);
    dd_xdesc_pin_free();
}

void gpu_domain_retire_light(void)
{
    const size_t retain_limit = GPU_DOMAIN_SCRATCH_RETAIN_CAP;
    DdBuf *buffers[] = {&g_bulk, &g_small, &g_pack, &g_dest, &g_keys, &g_xkeys, &g_xdesc, &g_topwalk, &g_hist, &g_seg_bounds};
    constexpr int nbuf = (int) (sizeof(buffers) / sizeof(buffers[0]));
    bool release[nbuf] = {};
    size_t retained = 0;
    const auto allocation_bytes = [](const DdBuf &buf) {
        return buf.p ? std::max((size_t)64 << 10, dd_cache_rounded_bytes(buf.cap)) : 0;
    };
    for(DdBuf *b : buffers) {retained += allocation_bytes(*b);}

    if(retained > retain_limit) {
        /* Free the largest buffers first until the retained set fits the bound. */
        while(retained > retain_limit) {
            int largest = -1;
            for(int i = 0; i < nbuf; i++) {
                if(!release[i] && buffers[i]->p && (largest < 0 || buffers[i]->cap > buffers[largest]->cap)) {largest = i;}
            }
            if(largest < 0) {break;}
            retained -= allocation_bytes(*buffers[largest]);
            release[largest] = true;
        }
    }
    bool need_fence = false;
    for(bool selected : release) {need_fence = need_fence || selected;}
    if(need_fence || g_hist_fence_pending) {
        Kokkos::fence("gpu_domain_retire_light");
        g_hist_fence_pending = false;
        for(int i = 0; i < nbuf; i++) {if(release[i]) {dd_buf_free_unfenced(*buffers[i]);}}
        if(!g_topwalk.p) {g_topwalk_valid = 0; g_topwalk_ntop = 0;}
        if(!g_hist.p) {g_hist_state.valid = false;}
        if(!g_seg_bounds.p) {g_seg_bounds_shadow.clear();}
    }
    g_hist_state.valid = false;
    if(g_pin_send_part_cap + g_pin_send_gas_cap > g_pin_send_retain_cap) {
        if(g_pin_send_part) {gizmo_gpu_free_pinned_host(g_pin_send_part); g_pin_send_part = nullptr; g_pin_send_part_cap = 0;}
        if(g_pin_send_gas) {gizmo_gpu_free_pinned_host(g_pin_send_gas); g_pin_send_gas = nullptr; g_pin_send_gas_cap = 0;}
    }

    g_dest_n = -1;
    g_keys_n = g_walk_n = -1;
    g_order_n = g_order_m = -1;
    g_domain_scratch_idle = true;
}

void gpu_domain_retire_full(void)
{
    gpu_domain_retire_light();
    dd_release_pinned_host_buffers();
}

extern "C" int gpu_domain_trim_if_idle(void)
{
    if(!g_domain_scratch_idle) {return 0;}
    const bool have_dev = g_bulk.p || g_dest.p || g_small.p || g_pack.p || g_keys.p || g_xkeys.p || g_xdesc.p || g_topwalk.p || g_hist.p || g_seg_bounds.p;
    const bool have_pin = g_pin_send_part || g_pin_send_gas || g_xdesc_pin
                       || g_pin_small_d2h
                       || g_pin_wakeup_extract || g_pin_home_wakeups || !g_host_home_wakeups.empty();
    if(!have_dev && !have_pin && !g_hist_fence_pending) {return 0;}
    if(have_dev || g_hist_fence_pending) {
        try {Kokkos::fence("gpu_domain_trim_if_idle");}
        catch(...) {return 0;}
        g_hist_fence_pending = false;
        for(DdBuf *buf : {&g_bulk, &g_dest, &g_small, &g_pack, &g_keys, &g_xkeys, &g_xdesc, &g_topwalk, &g_hist, &g_seg_bounds}) {
            dd_buf_free_unfenced(*buf);
        }
        g_seg_bounds_shadow.clear();
        g_topwalk_valid = 0;
        g_topwalk_ntop = 0;
        g_hist_state.valid = false;
    }
    if(have_pin) {
        dd_release_pinned_host_buffers();
    }
    return 1;
}

void gpu_domain_release(void)
{
    const bool have_scratch = g_bulk.p || g_keys.p || g_dest.p || g_small.p || g_pack.p || g_xkeys.p || g_xdesc.p || g_topwalk.p || g_hist.p || g_seg_bounds.p || g_hist_fence_pending;
    if(have_scratch) {Kokkos::fence("gpu_domain_release"); g_hist_fence_pending = false;}
    dd_buf_free_unfenced(g_bulk);
    dd_buf_free_unfenced(g_keys);
    dd_buf_free_unfenced(g_dest);
    dd_buf_free_unfenced(g_small);
    dd_buf_free_unfenced(g_pack);
    dd_buf_free_unfenced(g_xkeys);
    dd_buf_free_unfenced(g_xdesc);
    dd_buf_free_unfenced(g_topwalk);
    dd_buf_free_unfenced(g_hist);
    dd_buf_free_unfenced(g_seg_bounds);
    g_seg_bounds_shadow.clear();
    g_topwalk_valid = 0;
    g_topwalk_ntop = 0;
    g_hist_state.valid = false;
    dd_release_pinned_host_buffers();
    g_dest_n = -1;
    g_keys_n = g_walk_n = -1;
    g_order_n = g_order_m = -1;
}

namespace {

struct DdDispAcc {
    double v[6];
    double mim[6];
    double mnm[6];
    long long count[6];
};

struct DdDispReducer {
    using reducer          = DdDispReducer;
    using value_type       = DdDispAcc;
    using result_view_type = Kokkos::View<value_type, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    value_type *val;

    KOKKOS_INLINE_FUNCTION explicit DdDispReducer(value_type &v_) : val(&v_) {}
    KOKKOS_INLINE_FUNCTION void init(value_type &dst) const
    {
        for(int t = 0; t < 6; ++t) {
            dst.v[t] = 0.0;
            dst.mim[t] = 1.0e30;
            dst.mnm[t] = 0.0;
            dst.count[t] = 0;
        }
    }
    KOKKOS_INLINE_FUNCTION void join(value_type &dst, const value_type &src) const
    {
        for(int t = 0; t < 6; ++t) {
            dst.v[t] += src.v[t];
            if(src.mim[t] < dst.mim[t]) {dst.mim[t] = src.mim[t];}
            dst.mnm[t] += src.mnm[t];
            dst.count[t] += src.count[t];
        }
    }
    KOKKOS_INLINE_FUNCTION value_type &reference() const {return *val;}
    KOKKOS_INLINE_FUNCTION result_view_type view() const {return result_view_type(val);}
    KOKKOS_INLINE_FUNCTION bool references_scalar() const {return true;}
};

} // namespace

int gpu_domain_displacement_stats(int n, double v[6], double mim[6], double mnm[6], long long count[6])
{
    if(n <= 0 || !v || !mim || !mnm || !count || !P || !gpu_domain_takes(n) || gizmo_gpu_default_space_is_host()) {return 0;}
    auto phase = particle_arena::device_begin(particle_arena::fields(particle_arena::FG_GEOM), 0,
                                              "gpu_domain_displacement_stats");
    if(!phase.p) {particle_arena::device_end(phase); return 0;}
    const struct particle_data *pp = phase.p;
    DdDispAcc acc;
    for(int t = 0; t < 6; ++t) {acc.v[t] = 0.0; acc.mim[t] = 1.0e30; acc.mnm[t] = 0.0; acc.count[t] = 0;}
    const bool ok = dd_reduce("gpu_domain_displacement_stats", n, KOKKOS_LAMBDA(const int i, DdDispAcc &a) {
        const double m = (double) pp[i].Mass;
        if(m > 0.0) {
            const double v2 = pp[i].Vel.norm_sq();
            if(v2 > 0.0 && isfinite(v2)) {
                const int t = pp[i].Type;
                if(t >= 0 && t < 6) {
                    a.count[t] += 1;
                    a.v[t] += (t == 0) ? (m * v2) : v2;
                    if(a.mim[t] > m) {a.mim[t] = m;}
                    a.mnm[t] += m;
                }
            }
        }
    }, DdDispReducer(acc));
    particle_arena::device_end(phase);
    if(!ok) {return 0;}
    for(int t = 0; t < 6; ++t) {
        v[t] = acc.v[t];
        mim[t] = acc.mim[t];
        mnm[t] = acc.mnm[t];
        count[t] = acc.count[t];
    }
    return 1;
}
