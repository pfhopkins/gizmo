/* Source-reach map: exact routing of SYMMETRIC queries to remote top leaves (see source_reach_map.h). */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <limits>
#include <cmath>
#include <chrono>
#include <vector>
#include <new>
#include <algorithm>
#include <atomic>
#include <mutex>

#include <mpi.h>
#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../declarations/gpu_error_check.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "nlr_radius_policy.h"
#include "../core/proto.h"
#include "../core/timestep_functions.h"   /* aggregate_radius_bound */
#include "../gravity/forcetree.h"         /* force_hmax_per_type_particle_radius, tree_lifetime_drift */
#include "../system/mpi_alltoallv_typed.h" /* gizmo_mpi_alltoallv_p2p */
#include "ghost_exchange_functions.h"     /* gx_extended_overlap_wrap_and_test, gx_extended_wrapped_separation */
#include "ghost_symlist_lifecycle.h"      /* gizmo_ghost_safety_factor */
#include "mode_b_local_walker.h"          /* ModeBTopleafMap */
#include "../gravity/gpu_topology_build.h"
#include "../gravity/gpu_topology_finalize.h"  /* compact live top-node snapshot */
#include "../gravity/gpu_gravity_tree.h"  /* host AoS lease for the node-array fallbacks */
#include "../system/gpu_particles_arena.h" /* gizmo_gpu_memory_is_host_coherent */
#include "source_reach_map.h"
#include "gpu_neighbor_list.h"      /* gx_sender_invalidate_srm_recv */

namespace {

using SourceReachEntry = SourceReachDeviceSnapshot::ReachEntry;

/* One of this rank's top leaves, as a query's leaf U: its cube at the build and the lists other ranks sent for it. */
struct OwnLeaf {
    int leaf;
    float half_len;
    long long recv_first, recv_end;
};

int g_valid = 0;
/* Demand gate.  Every decision is rank-uniform (taken from vote results); only the local timings differ per rank. */
int g_wanted = 0;                 /* the map is to be built */
integertime g_tree_ti = -1;       /* armed at a tree build or moment refresh; -1 after a failed build, invalidate, or stale check */
int g_tree_usable = 0;            /* that build's usable flag */
double g_t_tree0 = -1;                           /* local wall clock: start of the current tree build */
long g_last_tree_gen = -1;                       /* force_treebuild_generation() of the tree whose account is open (rank-uniform) */
double g_tb_local = 0, g_b_local = -1;           /* local: last tree build time; map build time summed over the last mapped tree (-1: never built) */
bool g_tree_build_is_warm = false;
long g_warm_sample_gen = -1;
int g_warm_samples = 0;
double g_tb_warm = 0;            /* one rank-maximum sample per post-startup topology */
double g_tb_all = 0;                             /* the slowest rank's tree build time, from the last discovery vote */
double g_E_tree = 0;              /* corridor imbalance (slowest - fastest rank) summed over the current tree so far */
int g_n_tree = 0;                 /* the symmetric discoveries in that sum */
int g_map_this_tree = 0;          /* the current tree has a map */
double g_E_off_last = 0;          /* that sum over the last tree, or tree part, without a map */
int g_n_off_last = 0;             /* its discoveries */
double g_E_nogain = -1;           /* the unmapped imbalance at which the map last proved not worth its cost */
double g_B_all = -1;              /* the map's build cost, slowest rank (-1: never built) */
struct SrmDecaySample {
    uint64_t caller = 0;
    unsigned int radius_policy = 0, supply_mask = 0;
    double reach_scale = 0;
    long long workload[4] = {};  /* global queries, peak queries, peak sent and received envelopes */
    double fresh_time = 0, debt = 0;
    uint64_t last_used_seq = 0;
};
static constexpr int SRM_DECAY_SLOTS = 16;
SrmDecaySample g_decay_samples[SRM_DECAY_SLOTS];
uint64_t g_decay_use_seq = 0;
int g_cur_censored = 0;           /* the current tree's no-map imbalance includes a stopped cold call (a lower bound) */
int g_off_censored = 0;           /* the no-map baseline in g_E_off_last is such a lower bound */
int g_cur_vol_censored = 0;       /* the current tree's cold call aborted early on envelope volume before Alltoallv */
int g_off_vol_censored = 0;       /* g_E_off_last came from a volume-aborted probe (never use as measured off-rate) */
int g_vol_censored_nogain_trees = 0; /* consecutive mapped trees with !(saved > g_B_all) under a volume-censored baseline */
static int g_srm_discrete_hbm_world = -1;
static inline int srm_discrete_hbm_world(void)
{
    if(g_srm_discrete_hbm_world < 0) {
        int local = !gizmo_gpu_memory_is_host_coherent();
        MPI_Allreduce(&local, &g_srm_discrete_hbm_world, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    }
    return g_srm_discrete_hbm_world;
}
/* The censored baseline provides no savings estimate. On discrete HBM
 * start far enough out to avoid repeatedly triggering catastrophic envelope floods. */
static inline int srm_release_initial(void) { return srm_discrete_hbm_world() ? 64 : 2; }
static inline int srm_release_max(void)     { return srm_discrete_hbm_world() ? 256 : 16; }
int g_vol_censored_release_backoff = 0; /* zero until the first volume stop in this probe series */
integertime g_build_ti = 0;
double g_lifetime_drift = 0.0;    /* undilated drift factor over the tree's expected lifetime, from the build */
double g_scale_max = 1.0;         /* the largest j-side reach scale the lists cover */
std::vector<float> g_widen_allowed, g_growth_allowed;   /* per top leaf: motion and growth (divVmax x drift) the build allowed for */
std::vector<unsigned char> g_stale;                      /* per top leaf */
int g_stale_count = 0;                                   /* count of stale leaves on this rank (atomic) */
long g_build_hmax_gen = -1;                              /* force_hmax_refresh_generation() when current map was built */
long g_tree_hmax_gen = -1;                               /* force_hmax_refresh_generation() at the last source_reach_map_build() */
int g_b_dirty = 0;                                       /* 1 if g_b_local changed since last g_B_all sync (rank-uniform) */
int g_unused_mapped_trees = 0;                           /* consecutive mapped trees with zero symmetric discoveries (rank-uniform) */
constexpr long long SRM_STALE_REFRESH_INV_FRAC = 20;     /* defensive refresh at >= 5% stale top leaves (if built pre-density) */
constexpr long long SRM_STALE_REFRESH_ACTIVE_INV_FRAC = 20; /* ...and >= 5% of All.TotNumPart active globally */
/* Build guards (engineering limits, not bounds): a leaf whose lists would go to more leaves than this is left on the node
 * bound on every rank; a rank listing more entries than this in total, or still listing after a multiple of the tree build
 * time when the map was turned on by a volume-stopped probe, fails the build (the map is then off until it is shown to pay). */
constexpr long long SRM_BUILD_MAX_DESTS_PER_LEAF = 8192;
constexpr long long SRM_MAX_ENTRIES_PER_RANK = 1LL << 25;
constexpr long long SRM_MAX_BATCH_WORK = 1LL << 23;       /* host candidate workspace cap per batch (~320 MB) */
constexpr size_t SRM_WORK_CHUNK = 1u << 20;               /* flatten/evaluate <= 1M work items per chunk (~40 MB) to avoid 2x peak */
struct TopTreeWalkNode {
    double center[3];
    double half_len;
    float  half_enclose;
    int    leaf;
    int    next_rel;
    int    sib_rel;
};
std::vector<float> g_top_enclose;                        /* per top-level node: half side of a cube on its centre holding every leaf below at the build */
std::vector<TopTreeWalkNode> g_top_walk;                 /* host-RAM snapshot of replicated top-level tree for build_own_lists() */
std::vector<SourceReachEntry> g_recv;                   /* lists for this rank's leaves U, sorted by (U, T) */
float *g_covered = nullptr;  /* shared with the GPU hmax coverage check */
int g_covered_capacity = 0;
int g_covered_npart = 0;   /* live slots at build, -1 radius for absent members */
std::vector<OwnLeaf> g_own;                              /* sorted by leaf */
std::vector<int> g_leaf_to_own_slot;                     /* O(1) map leaf -> index in g_own (-1 if not owned) */
const ModeBTopleafMap *g_map = nullptr;
integertime g_now_ti = -1;
double g_now_drift = 0.0;
uint64_t g_build_gen = 1;
uint64_t g_stale_epoch = 1;

struct SplitPrepCache {
    SourceReachSplitPrep prep;
    uint64_t build_gen = 0;
    uint64_t stale_epoch = 0;
    uint64_t bound_epoch = 0;
    integertime ti_now = -1;
    unsigned int type_mask = 0;
    double j_reach_scale = -1.0;
    int valid = 0;
};
SplitPrepCache g_split_prep_cache;

struct SrmPreflightLeaf {
    int node;
    float widen_allowed, growth_allowed;
    unsigned char stale;
};

struct SrmPreflightDeviceCache {
    SrmPreflightLeaf *d_leaves = nullptr;
    int cap = 0;
    int *d_failed = nullptr;
    int *h_failed = nullptr;
    uint64_t build_gen = 0;
    uint64_t stale_epoch = 0;
    long tree_gen = -1;
    int node_base = -1;
    int n_topleaves = 0;
    bool valid = false;

    void release() {
        valid = false;
        build_gen = 0;
        stale_epoch = 0;
        tree_gen = -1;
        node_base = -1;
        n_topleaves = 0;
        if(d_leaves) {gizmo_gpu_free_device(d_leaves); d_leaves = nullptr;}
        cap = 0;
        if(d_failed) {gizmo_gpu_free_device(d_failed); d_failed = nullptr;}
        if(h_failed) {gizmo_gpu_free_pinned_host(h_failed); h_failed = nullptr;}
    }
};
SrmPreflightDeviceCache g_srm_preflight_cache;

/* Room the lists leave for a member's radius to rise other than by drift (the density update sets a new one at the time of the
 * build): a member is listed as if its radius were this factor larger, so a rise within it keeps the map valid.  Larger lists
 * cost envelopes; a rise beyond it turns the member's leaf to the node bound until the next build.  The value is a measured
 * performance choice, not a bound: on the fire and nuclear-zoom test problems all but ~1 in 50,000 post-density radii stay
 * within 10% of their value at the build (most within 1%), and 1.25 bought fewer stale leaves at more envelopes. */
const double SOURCE_REACH_RADIUS_MARGIN = 1.1;

/* Per-leaf drift allowance caps (measured performance choices, not correctness bounds): on long-lived
 * trees with high-divVmax nuclear leaves, uncapped divVmax * g_lifetime_drift clips grown_radius() to
 * All.MaxKernelRadius, causing O(NTopleaves) full-box scans in build_own_lists() (7-8 s on 64-1024 GPUs
 * in caar_x8 / caar_x128). Capping widen at 4x the leaf side and growth at 2.0 keeps build_own_lists()
 * O(0.1-0.5 s) while covering >99% of normal top-leaf drift; any fast leaf that later exceeds its cap
 * automatically falls back to the exact node bound in source_reach_map_verdict(). */
const double SOURCE_REACH_MAX_WIDEN_LEAF_MULT = 4.0;
const double SOURCE_REACH_MAX_GROWTH_ALLOWANCE = 2.0;

/* A separation brought to its nearest periodic image on every periodic axis, however many box lengths it spans.  The wrap
 * macros shift by one box length, which is enough between two points of the box; a top-level cube's centre can lie further
 * out (the tree's cube spans the longest side of a long box, and twice the box under RANDOMIZE_GRAVTREE), so every
 * separation the map tests comes through here before the shared overlap predicates wrap it.  The map is off in a shearing
 * box.  Inside the box (every separation of a cubic periodic box) this is the single wrap the predicates make anyway. */
KOKKOS_INLINE_FUNCTION void nearest_image(double &dx, double &dy, double &dz)
{
#if !(defined(BOX_SHEARING) && (BOX_SHEARING > 1))
    double wx = dx, wy = dy, wz = dz;
    NEAREST_XYZ(wx, wy, wz, 1);   /* Keep the exact multi-box and half-box tie behavior. */
    if(__builtin_expect(wx != dx, 0)) {dx -= boxSize_X * nearbyint(dx / boxSize_X);}
    if(__builtin_expect(wy != dy, 0)) {dy -= boxSize_Y * nearbyint(dy / boxSize_Y);}
    if(__builtin_expect(wz != dz, 0)) {dz -= boxSize_Z * nearbyint(dz / boxSize_Z);}
#else
    (void) dx; (void) dy; (void) dz;
#endif
}

/* Thread-local bounded chunk reservation over a shared atomic hard cap: reduces cross-core
 * atomic contention by 256x while strictly preserving `total <= limit` with zero overshoot
 * and refunding unused remainder on scope exit. */
struct SrmAtomicBudgetPool {
    std::atomic<long long> &used;
    long long limit;
    long long local_rem = 0;
    static constexpr long long CHUNK = 256;
    SrmAtomicBudgetPool(std::atomic<long long> &u, long long lim) : used(u), limit(lim) {}
    inline bool take_one(void)
    {
        if(__builtin_expect(local_rem > 0, 1)) { local_rem--; return true; }
        long long cur = used.load(std::memory_order_relaxed);
        while(cur < limit) {
            const long long avail = limit - cur;
            const long long grab = (avail < CHUNK) ? avail : CHUNK;
            if(used.compare_exchange_weak(cur, cur + grab, std::memory_order_relaxed, std::memory_order_relaxed)) {
                local_rem = grab - 1;
                return true;
            }
        }
        return false;
    }
    ~SrmAtomicBudgetPool()
    {
        if(local_rem > 0) { used.fetch_sub(local_rem, std::memory_order_relaxed); }
    }
};

struct alignas(64) SrmLeafDestState {
    long long dests;
    int aborted;
};
KOKKOS_INLINE_FUNCTION int map_overlap(double dx, double dy, double dz, double hwx, double hwy, double hwz, double R)
{
    /* gx_extended_overlap_wrap_and_test wraps any separation in [-1.5*L, 1.5*L] via NEAREST_XYZ;
     * only call multi-box nearest_image() when a separation exceeds one full box length. */
#if !(defined(BOX_SHEARING) && (BOX_SHEARING > 1))
    if(__builtin_expect(fabs(dx) > boxSize_X || fabs(dy) > boxSize_Y || fabs(dz) > boxSize_Z, 0)) {
        nearest_image(dx, dy, dz);
    }
#endif
    return gx_extended_overlap_wrap_and_test(dx, dy, dz, hwx, hwy, hwz, R);
}
KOKKOS_INLINE_FUNCTION void map_separation(double dx, double dy, double dz, double hwx, double *ax, double *ay, double *az)
{
#if !(defined(BOX_SHEARING) && (BOX_SHEARING > 1))
    if(__builtin_expect(fabs(dx) > boxSize_X || fabs(dy) > boxSize_Y || fabs(dz) > boxSize_Z, 0)) {
        nearest_image(dx, dy, dz);
    }
#endif
    gx_extended_wrapped_separation(dx, dy, dz, hwx, ax, ay, az);
}
inline double wall_seconds(void) {return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}

KOKKOS_INLINE_FUNCTION float float_at_or_above(double x) {float f = (float) x; return ((double) f >= x) ? f : nextafterf(f, INFINITY);}
KOKKOS_INLINE_FUNCTION float float_at_or_below(double x) {float f = (float) x; return ((double) f <= x) ? f : nextafterf(f, -INFINITY);}
/* A node bound another thread of the post-density update may be raising. */
template <class T> inline double load_relaxed(const T *p) {T v; __atomic_load(p, &v, __ATOMIC_RELAXED); return (double) v;}

/* The radius a member of radius h may reach after growth `growth` (divVmax times drift), or -1 if it cannot be bounded. */
inline double grown_radius(double h, double growth)
{
    int invalid = 0;
    const double r = aggregate_radius_bound(h, growth, 1.0, (double) All.MaxKernelRadius, &invalid);
    return invalid ? -1.0 : r;
}

/* Shared member-box overlap test for a received SourceReachEntry (SSOT between source_reach_map_verdict
 * and source_reach_map_collect_j_side): returns 1 if the entry's widened member box overlaps (pos, j_reach_scale*grown),
 * 0 if disjoint or no requested type is present, or -1 if grown_radius failed (caller falls back to node bound). */
inline int source_reach_entry_overlaps(const SourceReachEntry &e, const double center[3],
                                       double widen, double growth, const double pos[3],
                                       unsigned int type_mask, double j_reach_scale)
{
    double reach = -1.0;
    for(int t = 0; t < 6; t++) {if((type_mask & (1u << t)) && (double) e.reach[t] > reach) {reach = (double) e.reach[t];}}
    if(reach < 0.0) {return 0;}
    const double grown = grown_radius(reach, growth);
    if(!(grown >= 0.0)) {return -1;}
    double cc[3], hw[3];
    for(int k = 0; k < 3; k++) {
        cc[k] = center[k] + 0.5 * ((double) e.lo[k] + (double) e.hi[k]) - pos[k];
        hw[k] = 0.5 * ((double) e.hi[k] - (double) e.lo[k]) + widen;
        hw[k] += 1.0e-12 * (fabs(center[k]) + hw[k]);   /* the box is re-formed in double from float offsets: round outward */
    }
    return map_overlap(cc[0], cc[1], cc[2], hw[0], hw[1], hw[2], j_reach_scale * grown) ? 1 : 0;
}

inline int own_slot(int leaf)
{
    if(leaf >= 0 && leaf < (int) g_leaf_to_own_slot.size()) {return g_leaf_to_own_slot[(size_t) leaf];}
    int a = 0, b = (int) g_own.size();
    while(a < b) {const int m = (a + b) / 2; if(g_own[m].leaf < leaf) {a = m + 1;} else {b = m;}}
    return (a < (int) g_own.size() && g_own[a].leaf == leaf) ? a : -1;
}

/* The entry (t, u) in a range sorted by the key `first` then `second`, or nullptr. */
inline const SourceReachEntry *find_entry(const std::vector<SourceReachEntry> &v, long long first, long long end, int key1, int key2, int by_u)
{
    while(first < end) {
        const long long m = (first + end) / 2;
        const int k1 = by_u ? v[m].u_leaf : v[m].t_leaf, k2 = by_u ? v[m].t_leaf : v[m].u_leaf;
        if(k1 < key1 || (k1 == key1 && k2 < key2)) {first = m + 1;} else {end = m;}
    }
    if(first < (long long) v.size()) {
        const SourceReachEntry &e = v[first];
        if((by_u ? e.u_leaf : e.t_leaf) == key1 && (by_u ? e.t_leaf : e.u_leaf) == key2) {return &e;}
    }
    return nullptr;
}

/* Every other rank's top leaf whose cube meets the box (centre c, half widths hw) widened by R: f(leaf, uc, uh), which
 * returns 0 to stop the walk. Returns false on budget cancellation. Walks the host-RAM snapshot of the
 * replicated top-level tree only, never below a top leaf. */
template <bool check_budget = false, class F>
bool for_remote_leaves_near(const double c[3], const double hw[3], double R, F &&f,
                           double deadline = -1.0, int *stop_all = nullptr)
{
    const int n_top = (int) g_top_walk.size();
    int idx = (n_top > 0) ? 0 : -1;
    unsigned int steps = 0;
    while(idx >= 0 && idx < n_top) {
        if constexpr (check_budget) {
            if(__atomic_load_n(stop_all, __ATOMIC_RELAXED)) {return false;}
            if(deadline > 0 && (steps++ & 255) == 0 && wall_seconds() > deadline) {
                __atomic_store_n(stop_all, 1, __ATOMIC_RELAXED);
                return false;
            }
        }
        const TopTreeWalkNode &tw = g_top_walk[(size_t) idx];
        const double h = (double) tw.half_enclose;
        const int near = map_overlap(tw.center[0] - c[0], tw.center[1] - c[1],
                                     tw.center[2] - c[2], h + hw[0], h + hw[1], h + hw[2], R);
        if(tw.leaf >= 0) {
            if(near && DomainTask[tw.leaf] != ThisTask) {if(!f(tw.leaf, tw.center, tw.half_len)) {break;}}
            idx = tw.sib_rel;
        } else {
            idx = near ? tw.next_rel : tw.sib_rel;
        }
    }
    return true;
}

struct SourceReachMember {
    double pos[3];
    double off[3];
    double reach;
    double test;
    int    type;
};

struct SourceReachLeafBatch {
    int t_leaf = -1;
    std::vector<SourceReachMember> oct[8];
    double bc[8][3];
    double bhw[8][3];
    double max_test[8];
};

struct SourceReachWorkItem {
    int    batch_leaf;
    int    u_leaf;
    double uc[3];
    double uh;
};

/* The widest member alone can prove that the union exceeds the leaf budget.
 * Use the true leaf half-length for hits, even though the walk prunes with enclosing bounds. */
bool widest_member_exceeds_dest_budget(const SourceReachLeafBatch &ld, double deadline, int &stop_all, int &over_time)
{
    const SourceReachMember *widest = nullptr;
    for(const auto &oct : ld.oct) {
        if(!oct.empty() && (!widest || oct.front().test > widest->test)) {widest = &oct.front();}
    }
    if(!widest) {return false;}
    const double hw[3] = {0, 0, 0};
    long long hits = 0;
    over_time = !for_remote_leaves_near<true>(widest->pos, hw, widest->test, [&](int, const double uc[3], double uh) -> int {
        if(map_overlap(uc[0] - widest->pos[0], uc[1] - widest->pos[1], uc[2] - widest->pos[2],
                       uh, uh, uh, widest->test)) {hits++;}
        return hits <= SRM_BUILD_MAX_DESTS_PER_LEAF;
    }, deadline, &stop_all);
    return hits > SRM_BUILD_MAX_DESTS_PER_LEAF;
}

struct SourceReachDoubleAccum {
    int    u_leaf = -1;
    double lo[3]  = {INFINITY, INFINITY, INFINITY};
    double hi[3]  = {-INFINITY, -INFINITY, -INFINITY};
    double rr[6]  = {-1, -1, -1, -1, -1, -1};
};

/* Evaluate all 8 octants of `ld` against candidate remote leaf `wi`, updating (lo, hi, rr).
 * Returns 1 if any member overlapped, 0 otherwise. */
inline int eval_leaf_octants_against_remote(const SourceReachLeafBatch &ld, const SourceReachWorkItem &wi,
                                            double lo[3], double hi[3], double rr[6])
{
    int any = 0;
    for(int o = 0; o < 8; o++) {
        const std::vector<SourceReachMember> &om = ld.oct[o];
        if(om.empty()) {continue;}
        /* Combined x half-extent (ld.bhw[o][0] + wi.uh) is required for BOX_SHEARING > 1 straddle
         * detection in gx_extended_wrapped_separation(), while the gap subtracts ld.bhw[o][k] and wi.uh. */
        double gs[3];
        map_separation(wi.uc[0] - ld.bc[o][0], wi.uc[1] - ld.bc[o][1], wi.uc[2] - ld.bc[o][2],
                       ld.bhw[o][0] + wi.uh, &gs[0], &gs[1], &gs[2]);
        double gmax = 0;
        for(int k = 0; k < 3; k++) {gmax = DMAX(gmax, gs[k] - ld.bhw[o][k]);}
        const double glim = gmax * (1.0 - 1.0e-9) - wi.uh;
        if(ld.max_test[o] < glim) {continue;}
        const size_t n_oct = om.size();
        for(size_t ii = 0; ii < n_oct; ii++) {
            const SourceReachMember &m = om[ii];
            if(m.test < glim) {break;}
            if(!map_overlap(wi.uc[0] - m.pos[0], wi.uc[1] - m.pos[1], wi.uc[2] - m.pos[2],
                            wi.uh, wi.uh, wi.uh, m.test)) {continue;}
            any = 1;
            for(int k = 0; k < 3; k++) {lo[k] = DMIN(lo[k], m.off[k]); hi[k] = DMAX(hi[k], m.off[k]);}
            if(m.reach > rr[m.type]) {rr[m.type] = m.reach;}
        }
    }
    return any;
}

inline SourceReachEntry finalize_source_reach_entry(int t_leaf, int u_leaf,
                                                    double lo[3], double hi[3], const double rr[6])
{
    SourceReachEntry e;
    e.t_leaf = t_leaf; e.u_leaf = u_leaf;
    for(int k = 0; k < 3; k++) {
        if(lo[k] == 0.0) {lo[k] = 0.0;}   /* canonicalize signed zero for order-independent bounds */
        if(hi[k] == 0.0) {hi[k] = 0.0;}
        e.lo[k] = float_at_or_below(lo[k]);
        e.hi[k] = float_at_or_above(hi[k]);
    }
    for(int k = 0; k < 6; k++) {e.reach[k] = (rr[k] >= 0) ? float_at_or_above(rr[k]) : -1.0f;}
    return e;
}

using SrmExec = Kokkos::DefaultExecutionSpace;
using SrmRange = Kokkos::RangePolicy<SrmExec>;
template<class T>
using SrmBuildView = Kokkos::View<T *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

template<class T, bool Direct = false> struct SrmBuildBuffer {
    T *data = nullptr;
    size_t capacity = 0;
    bool exposed = false;
    size_t bytes() const {return capacity * sizeof(T);}
    void release()
    {
        if(data) {
            if(Kokkos::is_initialized() && !Kokkos::is_finalized()) {
                if constexpr (Direct) {gizmo_gpu_free_mpi_direct(data);}
                else {gizmo_gpu_free_device(data);}
            }
        }
        data = nullptr;
        capacity = 0;
        exposed = false;
    }
    void release_unfenced()
    {
        if(data) {
            if(Kokkos::is_initialized() && !Kokkos::is_finalized()) {
                if constexpr (Direct) {gizmo_gpu_free_mpi_direct(data);}
                else {gizmo_gpu_free_device_unfenced(data);}
            }
        }
        data = nullptr;
        capacity = 0;
        exposed = false;
    }
    void release_unexposed() {if(!exposed) {release();}}
    ~SrmBuildBuffer() {release();}
    bool reserve(size_t n, const char *label, size_t scratch_bytes = 0)
    {
        if constexpr (!Direct) {
            /* Reuse only a live allocation: capacity==0/data==nullptr must still take the
             * allocation path so callers never receive a null buffer reported as success. */
            if(data && n <= capacity) {
                if(scratch_bytes == 0 || gizmo_gpu_let_hbm_fits(scratch_bytes)) {return true;}
                return false;
            }
            release();
        }
        const size_t added = n > capacity ? n : 0;
        if(added > (SIZE_MAX - scratch_bytes) / sizeof(T) ||
           !gizmo_gpu_let_hbm_fits(added * sizeof(T) + scratch_bytes)) {return false;}
        if(data && n <= capacity) {return true;}
        if constexpr (Direct) {
            /* Retire addresses MPI may still have registered. A new address
             * can be returned immediately until the first send or receive. */
            release_unexposed();
            char *wire = reinterpret_cast<char *>(data);
            size_t bytes = 0;  /* Exact growth was admitted along with scratch. */
            const size_t padded = capacity + capacity / 4;
            if(padded > n && padded <= (SIZE_MAX - scratch_bytes) / sizeof(T) &&
               gizmo_gpu_let_hbm_fits(padded * sizeof(T) + scratch_bytes)) {
                bytes = capacity * sizeof(T);
            }
            if(!gizmo_gpu_grow_mpi_direct(wire, bytes, n * sizeof(T), label)) {return false;}
            data = reinterpret_cast<T *>(wire);
            capacity = bytes / sizeof(T);
            exposed = false;
        } else {
            data = static_cast<T *>(gizmo_gpu_alloc_device(n * sizeof(T), label));
            if(data) {capacity = n;}
        }
        return data != nullptr;
    }
};

static SrmBuildBuffer<SourceReachEntry, true> g_srm_device_outgoing;
static int g_srm_scratch_in_use_depth = 0;

struct SrmScratchInUseGuard {
    SrmScratchInUseGuard() { ++g_srm_scratch_in_use_depth; }
    ~SrmScratchInUseGuard() { --g_srm_scratch_in_use_depth; }
    SrmScratchInUseGuard(const SrmScratchInUseGuard &) = delete;
    SrmScratchInUseGuard &operator=(const SrmScratchInUseGuard &) = delete;
};

static inline size_t srm_scratch_retain_cap_bytes()
{
    const size_t r = (GizmoRanksPerGpu > 0) ? (size_t) GizmoRanksPerGpu : 1u;
    return (64ULL << 20) / r;
}

using SrmPinnedSpace = GIZMO_KOKKOS_PINNED_HOST_SPACE;
template<class T>
using SrmPinnedView = Kokkos::View<T *, SrmPinnedSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

static unsigned char *g_srm_pin_slab = nullptr;
static size_t g_srm_pin_slab_cap = 0;
static int g_srm_pin_in_flight = 0;
static constexpr size_t SRM_PIN_SLAB_MAX = 16ULL << 20;

static void srm_pin_slab_release(void)
{
    if(g_srm_pin_in_flight == 0 && g_srm_pin_slab) {
        gizmo_gpu_free_pinned_host(g_srm_pin_slab);
        g_srm_pin_slab = nullptr;
        g_srm_pin_slab_cap = 0;
    }
}

/* Stream-ordered pinned H2D/D2H staging cursor with RAII flight guard:
 * any early return, decline, or exception while async DMAs are armed fences
 * `exec` BEFORE returning (and BEFORE local device buffers are destroyed or
 * the persistent pinned slab can be reused/freed). */
struct SrmPinnedCursor {
    SrmExec exec;
    size_t off = 0;
    bool armed = false;
    bool enabled = false;

    explicit SrmPinnedCursor(const SrmExec &e)
        : exec(e), enabled(!gizmo_gpu_default_space_is_host() && (g_srm_pin_in_flight == 0))
    {
        ++g_srm_pin_in_flight;
    }
    SrmPinnedCursor(const SrmPinnedCursor &) = delete;
    SrmPinnedCursor &operator=(const SrmPinnedCursor &) = delete;

    void disarm()
    {
        armed = false;
        off = 0;
    }

    ~SrmPinnedCursor()
    {
        if(armed) {
            try { exec.fence("srm_pin_guard_cleanup"); }
            catch(...) { gizmo_fatal_fast_exit(90009201, "SRM pinned staging cleanup fence failed"); }
            armed = false;
        }
        --g_srm_pin_in_flight;
    }

    bool reserve_total(size_t total_bytes)
    {
        if(!enabled || total_bytes == 0 || total_bytes > SRM_PIN_SLAB_MAX) {return false;}
        if(total_bytes <= g_srm_pin_slab_cap) {return true;}
        if(off != 0 || armed) {return false;}
        const size_t grow = std::min(SRM_PIN_SLAB_MAX,
                                     std::max(total_bytes, std::max(size_t(2ULL << 20), g_srm_pin_slab_cap * 2)));
        auto *next = static_cast<unsigned char *>(gizmo_gpu_alloc_pinned_host(grow, "srm_pin_slab"));
        if(!next) {enabled = false; return false;}
        if(g_srm_pin_slab) {gizmo_gpu_free_pinned_host(g_srm_pin_slab);}
        g_srm_pin_slab = next;
        g_srm_pin_slab_cap = grow;
        return true;
    }

    template<class T>
    T *alloc(size_t n)
    {
        if(!enabled || n == 0) {return nullptr;}
        const size_t align = std::max(alignof(T), size_t(16));
        const size_t start = (off + align - 1) & ~(align - 1);
        if(n > (SIZE_MAX - start) / sizeof(T)) {return nullptr;}
        const size_t end = start + n * sizeof(T);
        if(end > SRM_PIN_SLAB_MAX) {return nullptr;}
        if(end > g_srm_pin_slab_cap) {
            if(off != 0 || armed) {return nullptr;}
            if(!reserve_total(end)) {return nullptr;}
        }
        off = end;
        return reinterpret_cast<T *>(g_srm_pin_slab + start);
    }

    template<class T>
    bool upload(T *dst_dev, const T *src_host, size_t n)
    {
        if(n == 0) {return true;}
        T *buf = alloc<T>(n);
        if(buf) {
            memcpy(buf, src_host, n * sizeof(T));
            Kokkos::deep_copy(exec, SrmBuildView<T>(dst_dev, n),
                              SrmPinnedView<const T>(buf, n));
            armed = true;
            return true;
        }
        return gizmo_gpu_copy_to_device_staged(dst_dev, src_host, n * sizeof(T)) != 0;
    }

    template<class T>
    T *download_async(const T *src_dev, size_t n)
    {
        if(n == 0) {return nullptr;}
        T *buf = alloc<T>(n);
        if(!buf) {return nullptr;}
        Kokkos::deep_copy(exec, SrmPinnedView<T>(buf, n),
                          SrmBuildView<const T>(src_dev, n));
        armed = true;
        return buf;
    }
};

bool srm_device_build_available()
{
    return !gizmo_gpu_default_space_is_host() && gizmo_particle_storage_device_reads_in_place();
}

/* The shared overlap predicate uses identical round-to-nearest operations on
 * host and device (including division and the multiply/subtract in a multi-box
 * wrap). Round the build reach out to cover library differences before either
 * walk uses it. Two ULPs each for host and device exp cost at most 8 epsilon
 * relative between the returned factors. The two rounded growth products
 * can add a few epsilon of relative error and up to three subnormal units
 * of absolute error. Apply both margins before scaling the grown radius so
 * the final multiply and add preserve its ordering with the host result.
 * The early log ceiling test in aggregate_radius_bound is inside its 1e-12
 * multiplicative margin: binary64 logs have magnitude below 745, so even a
 * two-ULP error in each log plus subtraction is smaller than that margin. */
KOKKOS_INLINE_FUNCTION double srm_device_grown_reach(double grown)
{
    return nextafter(grown * (1.0 + 16.0 * std::numeric_limits<double>::epsilon()) +
                     4.0 * std::numeric_limits<double>::denorm_min(), INFINITY);
}

struct SrmBuildLeaf {
    int node, owner;
    float widen, growth;
    int excluded = 0;
};

KOKKOS_INLINE_FUNCTION float srm_device_round(double x, bool up)
{
    if(x == 0.0) {return 0.0f;}
    return up ? float_at_or_above(x) : float_at_or_below(x);
}

constexpr int SRM_DEVICE_TILE = 32;
constexpr int SRM_DEVICE_WIDE_LEAF_CANDS = 8192;
constexpr int SRM_DEVICE_KEY_BITS = 21;
constexpr uint64_t SRM_DEVICE_KEY_MASK = (uint64_t{1} << SRM_DEVICE_KEY_BITS) - 1;

struct SrmDeviceCandidates {
    const TopTreeWalkNode *top;
    const SrmBuildLeaf *leaves;
    const double *max_test;
    int own_rank, ntop;

    KOKKOS_INLINE_FUNCTION uint64_t key(int t, int u) const
    {
        return (uint64_t(leaves[u].owner) << (2 * SRM_DEVICE_KEY_BITS))
             | (uint64_t(t) << SRM_DEVICE_KEY_BITS) | uint64_t(u);
    }

    /* One bounded walk per source leaf. Particle work is partitioned separately. */
    KOKKOS_INLINE_FUNCTION int walk(int t, uint64_t *keys) const
    {
        const double reach = max_test[t];
        if(reach < 0) {return 0;}
        const TopTreeWalkNode &src = top[leaves[t].node];
        int at = 0, n = 0, visits = 0;
        while(at >= 0) {
            if(at >= ntop || ++visits > ntop) {return -1;}
            const TopTreeWalkNode &dst = top[at];
            const double half = (double) dst.half_enclose + src.half_len;
            const bool near = map_overlap(dst.center[0] - src.center[0], dst.center[1] - src.center[1],
                                          dst.center[2] - src.center[2], half, half, half, reach);
            const int u = dst.leaf;
            if(near && u >= 0 && leaves[u].owner != own_rank) {
                if(n == SRM_DEVICE_WIDE_LEAF_CANDS) {return n + 1;}
                if(keys) {keys[n] = key(t, u);}
                ++n;
            }
            at = (near && u < 0) ? dst.next_rel : dst.sib_rel;
        }
        return n;
    }

    /* Subtree-bounded serial walk for a single node `start_node`, stopping before
     * `stop_sib` (= top[start_node].sib_rel). Returns hits in [0, max_hits],
     * max_hits + 1 if wide threshold exceeded, or -1 on topology/budget error. */
    KOKKOS_INLINE_FUNCTION int walk_subtree(int t, int start_node, int stop_sib,
                                            int max_hits, int visit_budget, int *visits_out) const
    {
        const double reach = max_test[t];
        if(reach < 0 || start_node < 0 || start_node >= ntop) {
            if(visits_out) {*visits_out = 0;}
            return (reach < 0) ? 0 : -1;
        }
        const TopTreeWalkNode &src = top[leaves[t].node];
        int at = start_node, n = 0, visits = 0;
        while(at >= 0 && at != stop_sib) {
            if(at >= ntop || ++visits > visit_budget) {
                if(visits_out) {*visits_out = visits;}
                return -1;
            }
            const TopTreeWalkNode &dst = top[at];
            const double half = (double) dst.half_enclose + src.half_len;
            const bool near = map_overlap(dst.center[0] - src.center[0], dst.center[1] - src.center[1],
                                          dst.center[2] - src.center[2], half, half, half, reach);
            const int u = dst.leaf;
            if(near && u >= 0 && leaves[u].owner != own_rank) {
                if(n == max_hits) {
                    if(visits_out) {*visits_out = visits;}
                    return n + 1;
                }
                ++n;
            }
            at = (near && u < 0) ? dst.next_rel : dst.sib_rel;
        }
        if(visits_out) {*visits_out = visits;}
        return n;
    }
};

struct SrmDeviceMember {
    double test;
    float reach;
};

struct SrmContributionMember {
    MyIDType id = 0, child = 0;
    decltype(particle_data::ID_generation) generation = 0;
    int leaf = -1, type = -1;
    double pos[3] = {}, test = -1.;
    float reach = -1.;
};

KOKKOS_INLINE_FUNCTION bool srm_same_contribution_member(const SrmContributionMember &a,
                                                         const SrmContributionMember &b)
{
    if(a.leaf != b.leaf) {return false;}
    if(a.leaf < 0) {return true;}
    return a.id == b.id && a.child == b.child && a.generation == b.generation && a.type == b.type
        && a.pos[0] == b.pos[0] && a.pos[1] == b.pos[1] && a.pos[2] == b.pos[2]
        && a.test == b.test && a.reach == b.reach;
}

KOKKOS_INLINE_FUNCTION bool srm_same_contribution_top(const TopTreeWalkNode &a, const TopTreeWalkNode &b)
{
    return a.center[0] == b.center[0] && a.center[1] == b.center[1] && a.center[2] == b.center[2]
        && a.half_len == b.half_len && a.half_enclose == b.half_enclose
        && a.leaf == b.leaf && a.next_rel == b.next_rel && a.sib_rel == b.sib_rel;
}

KOKKOS_INLINE_FUNCTION void srm_update_contribution_member(SrmContributionMember *proof, int *dirty,
                                                           int p, const SrmContributionMember &current)
{
    if(dirty) {
        const auto old = proof[p];
        if(!srm_same_contribution_member(old, current)) {
            if(old.leaf >= 0) {Kokkos::atomic_exchange(&dirty[old.leaf], 1);}
            if(current.leaf >= 0 && current.leaf != old.leaf) {Kokkos::atomic_exchange(&dirty[current.leaf], 1);}
        }
    }
    proof[p] = current;
}

static constexpr size_t SRM_CONTRIBUTION_CACHE_CAP_BYTES = 128ULL * 1024 * 1024;

struct SrmContributionCache {
    SrmBuildBuffer<SrmContributionMember> members;
    SrmBuildBuffer<TopTreeWalkNode> top;
    SrmBuildBuffer<SourceReachEntry> entries;
    std::vector<SrmBuildLeaf> leaves;
    uint64_t layout = 0;
    integertime tick = -1;
    int n_members = 0, n_top = 0, n_entries = 0;
    bool resident_top = false;
    bool valid = false, packed = false;

    void release()
    {
        valid = packed = false;
        members.release();
        top.release();
        entries.release();
        std::vector<SrmBuildLeaf>().swap(leaves);
        n_entries = 0;
    }

    bool fits(int np, int ntop, int records) const
    {
        if(GizmoRanksPerGpu <= 0) {return false;}
        const size_t bytes = std::max((size_t)np, members.capacity) * sizeof(SrmContributionMember)
                           + std::max((size_t)ntop, top.capacity) * sizeof(TopTreeWalkNode)
                           + std::max((size_t)records, entries.capacity) * sizeof(SourceReachEntry);
        return bytes <= SRM_CONTRIBUTION_CACHE_CAP_BYTES / (size_t)GizmoRanksPerGpu && gizmo_gpu_let_hbm_fits(0);
    }
};

static SrmContributionCache g_srm_contributions;

template<class EntryAt>
KOKKOS_INLINE_FUNCTION int srm_contribution_lower_bound(int n, uint64_t key,
                                                       const SrmDeviceCandidates &walk, const EntryAt &at)
{
    int first = 0;
    while(first < n) {
        const int mid = first + (n - first) / 2;
        const auto &e = at(mid);
        if(walk.key(e.t_leaf, e.u_leaf) < key) {first = mid + 1;}
        else {n = mid;}
    }
    return first;
}

KOKKOS_INLINE_FUNCTION int srm_device_source(uint64_t key) {return (key >> SRM_DEVICE_KEY_BITS) & SRM_DEVICE_KEY_MASK;}
KOKKOS_INLINE_FUNCTION int srm_device_dest(uint64_t key) {return key & SRM_DEVICE_KEY_MASK;}

KOKKOS_INLINE_FUNCTION uint64_t srm_double_to_u64(double x)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return (uint64_t) __double_as_longlong(x);
#else
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

KOKKOS_INLINE_FUNCTION double srm_u64_to_double(uint64_t u)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __longlong_as_double((long long) u);
#else
    double x = 0.0;
    memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

KOKKOS_INLINE_FUNCTION void srm_init_bound(SourceReachEntry &e, uint64_t key)
{
    e.t_leaf = srm_device_source(key); e.u_leaf = srm_device_dest(key);
    for(int d = 0; d < 3; ++d) {e.lo[d] = INFINITY; e.hi[d] = -INFINITY;}
    for(int k = 0; k < 6; ++k) {e.reach[k] = -1.0f;}
}

KOKKOS_INLINE_FUNCTION int srm_lower_bound(const uint64_t *keys, int n, uint64_t key)
{
    int lo = 0, hi = n;
    while(lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if(keys[mid] < key) {lo = mid + 1;} else {hi = mid;}
    }
    return lo;
}

struct SrmWideParticle {
    double pos[3];
    double test;
    double upper_test;
    float reach;
    int type;
};

struct SrmWideLeafBox {
    double bc[3];
    double bhw[3];
    double max_test;
    int t_leaf;
    int p_begin;
    int p_end;
};

struct SrmWideScratch {
    SrmBuildBuffer<int> wide_of_leaf, p_order, hit_counts, strip_offsets;
    SrmBuildBuffer<uint64_t> p_keys, strip_keys;
    SrmBuildBuffer<SrmWideParticle> particles;
    SrmBuildBuffer<SrmWideLeafBox> boxes;
    void release_all_unfenced()
    {
        wide_of_leaf.release_unfenced();
        p_order.release_unfenced();
        hit_counts.release_unfenced();
        strip_offsets.release_unfenced();
        p_keys.release_unfenced();
        strip_keys.release_unfenced();
        particles.release_unfenced();
        boxes.release_unfenced();
    }
    void release_all()
    {
        const bool any = wide_of_leaf.data || p_order.data || hit_counts.data || strip_offsets.data
                      || p_keys.data || strip_keys.data || particles.data || boxes.data;
        if(any) {
            try {Kokkos::fence("srm_wide_scratch_release");}
            catch(...) {gizmo_fatal_fast_exit(90009201, "SRM wide scratch release fence failed");}
            release_all_unfenced();
        }
    }
};

struct SrmWideBounds {
    SrmBuildBuffer<uint64_t> keys;
    SrmBuildBuffer<SourceReachEntry> bounds;
    int size = 0;
};

/* Keep the enclosing type of the wide-list CUDA device lambdas at file scope. */
struct SrmBuildCompletion {
    const SrmExec &exec;
    double deadline;

    bool expired() const {return deadline > 0 && wall_seconds() > deadline;}

    bool operator()(const char *label, int n) const
    {
        exec.fence(label);
        return gizmo_gpu_check_last_error(label, n, -1, false) == 0 && !expired();
    }
};

bool srm_build_wide_bounds(const SrmExec &exec, const SrmDeviceCandidates &walk,
                           const int *wide, int *offsets, const int *starts, const int *counts,
                           const int *sorted, const int *membership, const SrmDeviceMember *members,
                           int np, int nl, int *error, const SrmBuildCompletion &complete,
                           SrmWideScratch &scratch, SrmWideBounds &result,
                           std::vector<int> &aborted_ids, long long &n_hits)
{
    constexpr int W_BATCH = 32;
    constexpr int MAX_DESTS = (int) SRM_BUILD_MAX_DESTS_PER_LEAF;
    if(!scratch.wide_of_leaf.reserve(nl, "srm_wide_of_leaf")) {return false;}
    auto *d_wide_of_leaf = scratch.wide_of_leaf.data;

    int n_wide = 0;
    Kokkos::parallel_scan("srm_scan_wide_ids", SrmRange(exec, 0, nl),
                          KOKKOS_LAMBDA(int t, int &sum, bool final) {
        if(final) {d_wide_of_leaf[t] = wide[t] ? sum : -1;}
        if(wide[t]) {++sum;}
    }, n_wide);
    long long n_particles = 0;
    Kokkos::parallel_scan("srm_scan_wide_particles", SrmRange(exec, 0, nl),
                          KOKKOS_LAMBDA(int t, long long &sum, bool final) {
        if(final) {offsets[t] = sum <= INT_MAX ? (int) sum : 0;}
        if(wide[t]) {sum += counts[t];}
    }, n_particles);
    if(!complete("srm_scan_wide_particles", nl) ||
       n_wide <= 0 || n_wide >= (1 << 20) || n_particles <= 0 || n_particles > np) {return false;}

    const int n_wp = (int) n_particles;
    const int strip_cap = std::min(n_wide, W_BATCH);
    if(!scratch.boxes.reserve(n_wide, "srm_wide_boxes") ||
       !scratch.hit_counts.reserve(n_wide, "srm_wide_hit_counts") ||
       !scratch.strip_offsets.reserve(strip_cap, "srm_wide_strip_offsets") ||
       !scratch.p_order.reserve(n_wp, "srm_wide_p_order") ||
       !scratch.p_keys.reserve(n_wp, "srm_wide_p_keys",
                               size_t(n_wp) * 2 * (sizeof(uint64_t) + sizeof(int))) ||
       !scratch.particles.reserve(n_wp, "srm_wide_particles") ||
       !scratch.strip_keys.reserve((size_t) strip_cap * (size_t) MAX_DESTS, "srm_wide_strip_keys")) {return false;}

    auto *d_boxes = scratch.boxes.data;
    auto *d_hit_counts = scratch.hit_counts.data;
    auto *d_p_order = scratch.p_order.data;
    auto *d_p_keys = scratch.p_keys.data;
    auto *d_wp = scratch.particles.data;
    auto *d_strip_keys = scratch.strip_keys.data;
    const auto *pp = P;

    /* Populate wide-leaf metadata (t_leaf, p_begin, p_end, max_test). */
    Kokkos::parallel_for("srm_init_wide_boxes", SrmRange(exec, 0, nl), KOKKOS_LAMBDA(int t) {
        const int w = d_wide_of_leaf[t];
        if(w < 0) {return;}
        auto &b = d_boxes[w];
        b.t_leaf = t;
        b.p_begin = offsets[t];
        b.p_end = offsets[t] + counts[t];
        b.max_test = walk.max_test[t];
        for(int d = 0; d < 3; ++d) {b.bc[d] = 0.0; b.bhw[d] = 0.0;}
    });

    /* Compute exact conservative tight particle bounding box (bc, bhw) for each wide leaf
     * using TeamPolicy(n_wide, 32), matching host build_own_lists() with outward rounding. */
    using TileTeam = Kokkos::TeamPolicy<SrmExec>;
    using BoxScratch = Kokkos::View<double[6][SRM_DEVICE_TILE], Kokkos::LayoutRight,
                                    typename SrmExec::scratch_memory_space,
                                    Kokkos::MemoryUnmanaged>;
    const int team_size = gizmo_gpu_default_space_is_host() ? 1 : SRM_DEVICE_TILE;
    const auto box_policy = TileTeam(exec, n_wide, team_size)
                            .set_scratch_size(0, Kokkos::PerTeam(BoxScratch::shmem_size()));
    Kokkos::parallel_for("srm_wide_leaf_boxes", box_policy, KOKKOS_LAMBDA(const TileTeam::member_type &team) {
        const int w = team.league_rank();
        auto &b = d_boxes[w];
        const int t = b.t_leaf;
        const int first = starts[t], cnt = counts[t];
        const auto &src = walk.top[walk.leaves[t].node];
        const BoxScratch sc(team.team_scratch(0));
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, SRM_DEVICE_TILE), [&](int lane) {
            double lo[3] = {INFINITY, INFINITY, INFINITY};
            double hi[3] = {-INFINITY, -INFINITY, -INFINITY};
            for(int j = lane; j < cnt; j += SRM_DEVICE_TILE) {
                const int p = sorted[first + j];
                if(p < 0 || p >= np) {Kokkos::atomic_exchange(error, 1); continue;}
                if(members[p].test < 0.0) {continue;}
                if(membership[p] != t) {Kokkos::atomic_exchange(error, 1); continue;}
                double dx = pp[p].Pos[0] - src.center[0];
                double dy = pp[p].Pos[1] - src.center[1];
                double dz = pp[p].Pos[2] - src.center[2];
                nearest_image(dx, dy, dz);
                const double off[3] = {dx, dy, dz};
                for(int d = 0; d < 3; ++d) {
                    if(off[d] < lo[d]) {lo[d] = off[d];}
                    if(off[d] > hi[d]) {hi[d] = off[d];}
                }
            }
            for(int d = 0; d < 3; ++d) {sc(d, lane) = lo[d]; sc(d + 3, lane) = hi[d];}
        });
        team.team_barrier();
        for(int stride = SRM_DEVICE_TILE / 2; stride > 0; stride /= 2) {
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, stride), [&](int lane) {
                for(int d = 0; d < 3; ++d) {
                    const double lo2 = sc(d, lane + stride), hi2 = sc(d + 3, lane + stride);
                    if(lo2 < sc(d, lane)) {sc(d, lane) = lo2;}
                    if(hi2 > sc(d + 3, lane)) {sc(d + 3, lane) = hi2;}
                }
            });
            team.team_barrier();
        }
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            if(sc(0, 0) <= sc(3, 0)) {
                for(int d = 0; d < 3; ++d) {
                    const double lo = sc(d, 0), hi = sc(d + 3, 0);
                    b.bc[d] = src.center[d] + 0.5 * (lo + hi);
                    const double hw = 0.5 * (hi - lo);
                    b.bhw[d] = hw + 1.0e-12 * (fabs(src.center[d]) + fabs(lo) + fabs(hi) + src.half_len);
                }
            } else {
                for(int d = 0; d < 3; ++d) {b.bc[d] = src.center[d]; b.bhw[d] = src.half_len;}
            }
        });
    });

    /* Build (wide_idx, descending test) sort keys across all wide-leaf particles.
     * The top 44 bits of finite IEEE-754 double >= 0 are strictly monotone in test;
     * rounding the discarded low 20 bits to 1 gives a monotone upper_test >= test. */
    Kokkos::parallel_for("srm_wide_particle_keys", SrmRange(exec, 0, n_wp), KOKKOS_LAMBDA(int i) {
        int lo = 0, hi = n_wide;
        while(lo + 1 < hi) {
            const int mid = lo + (hi - lo) / 2;
            if(d_boxes[mid].p_begin <= i) {lo = mid;} else {hi = mid;}
        }
        const int t = d_boxes[lo].t_leaf;
        const int p = sorted[starts[t] + (i - d_boxes[lo].p_begin)];
        d_p_order[i] = p;
        if(p < 0 || p >= np || (members[p].test >= 0.0 && membership[p] != t)) {
            Kokkos::atomic_exchange(error, 1);
            d_p_keys[i] = (uint64_t(lo) << 44) | 0xFFFFFFFFFFFULL;
            return;
        }
        const double tv0 = members[p].test;
        if(tv0 < 0.0) {
            d_p_keys[i] = (uint64_t(lo) << 44) | 0xFFFFFFFFFFFULL;
        } else {
            const double tv = (tv0 == 0.0) ? 0.0 : tv0;
            const uint64_t bits = srm_double_to_u64(tv);
            d_p_keys[i] = (uint64_t(lo) << 44) | ((~bits) >> 20);
        }
    });
    if(n_wp > 1) {
        Kokkos::Experimental::sort_by_key(exec, SrmBuildView<uint64_t>(d_p_keys, n_wp),
                                          SrmBuildView<int>(d_p_order, n_wp));
    }
    Kokkos::parallel_for("srm_pack_wide_particles", SrmRange(exec, 0, n_wp), KOKKOS_LAMBDA(int i) {
        const int p = d_p_order[i];
        SrmWideParticle wp{};
        if(p < 0 || p >= np || members[p].test < 0.0) {
            wp.test = -1.0;
            wp.upper_test = -1.0;
            wp.reach = -1.0f;
            wp.type = 0;
        } else {
            wp.pos[0] = pp[p].Pos[0];
            wp.pos[1] = pp[p].Pos[1];
            wp.pos[2] = pp[p].Pos[2];
            const double tv = (members[p].test == 0.0) ? 0.0 : members[p].test;
            wp.test = tv;
            wp.upper_test = srm_u64_to_double(srm_double_to_u64(tv) | 0xFFFFFULL);
            wp.reach = members[p].reach;
            wp.type = pp[p].Type;
        }
        d_wp[i] = wp;
    });
    if(!complete("srm_pack_wide_particles", n_wp)) {return false;}

    std::vector<SrmWideLeafBox> boxes_host(n_wide);
    if(!gizmo_gpu_copy_from_device_staged(boxes_host.data(), d_boxes, size_t(n_wide) * sizeof(SrmWideLeafBox))) {
        return false;
    }

    /* Pass 1: Strip-batched direct foreign-leaf hit detection with descending early exit.
     * Tests every foreign top leaf u directly against the leaf's exact cube (eliminating
     * tree-walk pruning edge cases and single-thread outlier walks) and bounds memory to
     * W_BATCH * MAX_DESTS keys (~2 MB) regardless of particle count. */
    Kokkos::deep_copy(exec, SrmBuildView<int>(d_hit_counts, n_wide), 0);
    std::vector<uint64_t> multi_surv_keys;
    long long total_surv = 0;
    const bool single_strip = (n_wide <= W_BATCH);

    for(int w0 = 0; w0 < n_wide; w0 += W_BATCH) {
        const int nw = std::min(W_BATCH, n_wide - w0);
        Kokkos::parallel_for("srm_detect_wide_hits", SrmRange(exec, 0, nl), KOKKOS_LAMBDA(int u) {
            if(walk.leaves[u].owner == walk.own_rank) {return;}
            const auto &dst = walk.top[walk.leaves[u].node];
            const double ux = dst.center[0], uy = dst.center[1], uz = dst.center[2], uh = dst.half_len;
            for(int lw = 0; lw < nw; ++lw) {
                const int w = w0 + lw;
                if(Kokkos::atomic_load(&d_hit_counts[w]) > MAX_DESTS) {continue;}
                const auto &b = d_boxes[w];
                double gs[3];
                map_separation(ux - b.bc[0], uy - b.bc[1], uz - b.bc[2], b.bhw[0] + uh, &gs[0], &gs[1], &gs[2]);
                double gmax = 0.0;
                for(int d = 0; d < 3; ++d) {
                    const double g = gs[d] - b.bhw[d];
                    if(g > gmax) {gmax = g;}
                }
                const double box_scale = fabs(ux) + fabs(uy) + fabs(uz)
                                       + fabs(b.bc[0]) + fabs(b.bc[1]) + fabs(b.bc[2])
                                       + boxSize_X + boxSize_Y + boxSize_Z;
                const double glim = gmax * (1.0 - 1.0e-9) - uh
                                  - 16.0 * std::numeric_limits<double>::epsilon() * box_scale;
                if(b.max_test < glim) {continue;}
                for(int k = b.p_begin; k < b.p_end; ++k) {
                    const auto &wp = d_wp[k];
                    if(wp.test < 0.0 || wp.upper_test < glim) {break;}
                    if(map_overlap(ux - wp.pos[0], uy - wp.pos[1], uz - wp.pos[2], uh, uh, uh, wp.test)) {
                        const int slot = Kokkos::atomic_fetch_add(&d_hit_counts[w], 1);
                        if(slot < MAX_DESTS) {
                            d_strip_keys[(size_t) lw * (size_t) MAX_DESTS + (size_t) slot] = walk.key(b.t_leaf, u);
                        }
                        break;
                    }
                }
            }
        });
        if(!complete("srm_detect_wide_hits", nl)) {return false;}

        std::vector<int> strip_hc(nw, 0);
        if(!gizmo_gpu_copy_from_device_staged(strip_hc.data(), d_hit_counts + w0, size_t(nw) * sizeof(int))) {
            return false;
        }
        std::vector<int> strip_out_off(nw, -1);
        long long strip_surv = 0;
        for(int lw = 0; lw < nw; ++lw) {
            const int hc = strip_hc[lw];
            if(hc > MAX_DESTS) {
                aborted_ids.push_back(boxes_host[w0 + lw].t_leaf);
            } else if(hc > 0) {
                if(total_surv + strip_surv + hc > SRM_MAX_ENTRIES_PER_RANK ||
                   total_surv + strip_surv + hc > INT_MAX) {return false;}
                strip_out_off[lw] = (int) strip_surv;
                strip_surv += hc;
            }
        }
        if(single_strip) {
            total_surv = strip_surv;
            if(total_surv > 0) {
                if(!result.keys.reserve((size_t) total_surv, "srm_wide_keys",
                                        (size_t) total_surv * 2 * sizeof(uint64_t))) {return false;}
                if(!gizmo_gpu_copy_to_device_staged(scratch.strip_offsets.data, strip_out_off.data(),
                                                    size_t(nw) * sizeof(int))) {return false;}
                auto *d_out_keys = result.keys.data;
                auto *d_strip_off = scratch.strip_offsets.data;
                Kokkos::parallel_for("srm_compact_wide_keys",
                                     SrmRange(exec, 0, nw * MAX_DESTS), KOKKOS_LAMBDA(int idx) {
                    const int lw = idx / MAX_DESTS;
                    const int slot = idx - lw * MAX_DESTS;
                    const int off = d_strip_off[lw];
                    if(off >= 0 && slot < d_hit_counts[lw]) {
                        d_out_keys[off + slot] = d_strip_keys[idx];
                    }
                });
            }
        } else if(strip_surv > 0) {
            const size_t prev_sz = multi_surv_keys.size();
            multi_surv_keys.resize(prev_sz + (size_t) strip_surv);
            for(int lw = 0; lw < nw; ++lw) {
                if(strip_out_off[lw] < 0) {continue;}
                const int hc = strip_hc[lw];
                if(!gizmo_gpu_copy_from_device_staged(
                       multi_surv_keys.data() + prev_sz + (size_t) strip_out_off[lw],
                       d_strip_keys + (size_t) lw * (size_t) MAX_DESTS,
                       size_t(hc) * sizeof(uint64_t))) {return false;}
            }
            total_surv += strip_surv;
        }
    }

    n_hits = total_surv;
    if(total_surv == 0) {
        result.size = 0;
        return true;
    }
    if(!single_strip) {
        if(!result.keys.reserve((size_t) total_surv, "srm_wide_keys",
                                (size_t) total_surv * 2 * sizeof(uint64_t))) {return false;}
        if(!gizmo_gpu_copy_to_device_staged(result.keys.data, multi_surv_keys.data(),
                                            size_t(total_surv) * sizeof(uint64_t))) {return false;}
    }

    const int n_surv = (int) total_surv;
    if(n_surv > 1) {
        Kokkos::sort(exec, SrmBuildView<uint64_t>(result.keys.data, (size_t) n_surv));
    }
    if(!result.bounds.reserve((size_t) n_surv, "srm_wide_bounds")) {return false;}
    auto *d_out_keys = result.keys.data;
    auto *d_out = result.bounds.data;

    /* Pass 2: Cooperative TeamPolicy exact bound reduction for surviving (t_leaf, u_leaf) pairs. */
    using TileScratch = Kokkos::View<float[12][SRM_DEVICE_TILE], Kokkos::LayoutRight,
                                     typename SrmExec::scratch_memory_space,
                                     Kokkos::MemoryUnmanaged>;
    const auto red_policy = TileTeam(exec, n_surv, team_size)
                            .set_scratch_size(0, Kokkos::PerTeam(TileScratch::shmem_size()));
    Kokkos::parallel_for("srm_reduce_wide_bounds", red_policy, KOKKOS_LAMBDA(const TileTeam::member_type &team) {
        const int i = team.league_rank();
        const uint64_t key = d_out_keys[i];
        const int t = srm_device_source(key), u = srm_device_dest(key);
        const int w = d_wide_of_leaf[t];
        const auto &b = d_boxes[w];
        const auto &src = walk.top[walk.leaves[t].node];
        const auto &dst = walk.top[walk.leaves[u].node];
        const double ux = dst.center[0], uy = dst.center[1], uz = dst.center[2], uh = dst.half_len;
        double gs[3];
        map_separation(ux - b.bc[0], uy - b.bc[1], uz - b.bc[2], b.bhw[0] + uh, &gs[0], &gs[1], &gs[2]);
        double gmax = 0.0;
        for(int d = 0; d < 3; ++d) {
            const double g = gs[d] - b.bhw[d];
            if(g > gmax) {gmax = g;}
        }
        const double box_scale = fabs(ux) + fabs(uy) + fabs(uz)
                               + fabs(b.bc[0]) + fabs(b.bc[1]) + fabs(b.bc[2])
                               + boxSize_X + boxSize_Y + boxSize_Z;
        const double glim = gmax * (1.0 - 1.0e-9) - uh
                          - 16.0 * std::numeric_limits<double>::epsilon() * box_scale;
        const TileScratch tile(team.team_scratch(0));
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, SRM_DEVICE_TILE), [&](int lane) {
            float lo[3] = {INFINITY, INFINITY, INFINITY};
            float hi[3] = {-INFINITY, -INFINITY, -INFINITY};
            float rr[6] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
            for(int k = b.p_begin + lane; k < b.p_end; k += SRM_DEVICE_TILE) {
                const auto &wp = d_wp[k];
                if(wp.test < 0.0 || wp.upper_test < glim) {break;}
                if(!map_overlap(ux - wp.pos[0], uy - wp.pos[1], uz - wp.pos[2], uh, uh, uh, wp.test)) {continue;}
                double dx = wp.pos[0] - src.center[0];
                double dy = wp.pos[1] - src.center[1];
                double dz = wp.pos[2] - src.center[2];
                nearest_image(dx, dy, dz);
                lo[0] = fminf(lo[0], srm_device_round(dx, false)); hi[0] = fmaxf(hi[0], srm_device_round(dx, true));
                lo[1] = fminf(lo[1], srm_device_round(dy, false)); hi[1] = fmaxf(hi[1], srm_device_round(dy, true));
                lo[2] = fminf(lo[2], srm_device_round(dz, false)); hi[2] = fmaxf(hi[2], srm_device_round(dz, true));
                rr[wp.type] = fmaxf(rr[wp.type], wp.reach);
            }
            for(int d = 0; d < 3; ++d) {tile(d, lane) = lo[d]; tile(d + 3, lane) = hi[d];}
            for(int k = 0; k < 6; ++k) {tile(k + 6, lane) = rr[k];}
        });
        team.team_barrier();
        for(int stride = SRM_DEVICE_TILE / 2; stride > 0; stride /= 2) {
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, stride), [&](int lane) {
                for(int d = 0; d < 3; ++d) {tile(d, lane) = fminf(tile(d, lane), tile(d, lane + stride));}
                for(int k = 3; k < 12; ++k) {tile(k, lane) = fmaxf(tile(k, lane), tile(k, lane + stride));}
            });
            team.team_barrier();
        }
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            auto &e = d_out[i];
            e.t_leaf = t;
            e.u_leaf = u;
            for(int d = 0; d < 3; ++d) {e.lo[d] = tile(d, 0); e.hi[d] = tile(d + 3, 0);}
            for(int k = 0; k < 6; ++k) {e.reach[k] = tile(k + 6, 0);}
        });
    });
    if(!complete("srm_reduce_wide_bounds", n_surv)) {return false;}
    result.size = n_surv;
    return true;
}

enum SrmDeviceListDecline : unsigned {
    SRM_DEC_UNAVAILABLE = 1u << 0,
    SRM_DEC_TREE_VIEW   = 1u << 1,
    SRM_DEC_MEMBERSHIP  = 1u << 2,
    SRM_DEC_INIT        = 1u << 3,
    SRM_DEC_MEMBER      = 1u << 4,
    SRM_DEC_PAIRS_CAP   = 1u << 5,
    SRM_DEC_PAIRS_ALLOC = 1u << 6,
    SRM_DEC_TILES_CAP   = 1u << 7,
    SRM_DEC_TILE        = 1u << 8,
    SRM_DEC_OUTPUT      = 1u << 9,
    SRM_DEC_DEADLINE    = 1u << 10,
    SRM_DEC_WIDE        = 1u << 11,
    SRM_DEC_MASK_BITS   = (1u << 16) - 1u,
    SRM_DEC_VOTE_OK_ZERO   = 1u << 28,
    SRM_DEC_VOTE_OK_ONE    = 1u << 29,
    SRM_DEC_VOTE_HAS_ABORT = 1u << 30,
};

struct SrmDeviceListTiming {
    double gather_cover = 0., candidate_enum = 0., route_index = 0., d2h_counts = 0.;
    int reused = 0;
    bool reuse_probed = false, reuse_declined = false;
    bool seed_offered = false, seed_saved = false;

    void finish(double &part, double &from)
    {
        const double now = MPI_Wtime();
        part += now - from;
        from = now;
    }
};

/* Persistent bounded build scratch (eliminates ~20 hipMalloc/hipFree + fence pairs per treebuild).
 * Trimmed automatically when exceeding srm_scratch_retain_cap_bytes(), on HBM pressure, and at shutdown. */
struct SrmBuildScratch {
    SrmBuildBuffer<TopTreeWalkNode> top;
    SrmBuildBuffer<SrmBuildLeaf> leaves;
    SrmBuildBuffer<SrmDeviceMember> member;
    SrmBuildBuffer<double> max_test;
    SrmBuildBuffer<int> leaf_counts, leaf_offsets, wide_flags, leaf_visits, status, rank_counts, merge_order, own_leaves;
    SrmBuildBuffer<int> out_meta, aborted_dev, dirty_flags, combined_order;
    SrmBuildBuffer<unsigned long long> spec_ctrl;
    SrmBuildBuffer<uint64_t> subtasks;
    SrmBuildBuffer<long long> tile_offsets;

    size_t total_bytes() const
    {
        return top.bytes() + leaves.bytes() + member.bytes() + max_test.bytes()
             + leaf_counts.bytes() + leaf_offsets.bytes() + wide_flags.bytes() + leaf_visits.bytes()
             + status.bytes() + rank_counts.bytes() + merge_order.bytes() + own_leaves.bytes()
             + out_meta.bytes() + aborted_dev.bytes() + dirty_flags.bytes() + combined_order.bytes()
             + spec_ctrl.bytes() + subtasks.bytes() + tile_offsets.bytes();
    }

    void release_all_unfenced()
    {
        top.release_unfenced(); leaves.release_unfenced(); member.release_unfenced(); max_test.release_unfenced();
        leaf_counts.release_unfenced(); leaf_offsets.release_unfenced(); wide_flags.release_unfenced();
        leaf_visits.release_unfenced(); status.release_unfenced(); rank_counts.release_unfenced();
        merge_order.release_unfenced(); own_leaves.release_unfenced(); out_meta.release_unfenced();
        aborted_dev.release_unfenced(); dirty_flags.release_unfenced(); combined_order.release_unfenced();
        spec_ctrl.release_unfenced(); subtasks.release_unfenced(); tile_offsets.release_unfenced();
    }
};
static SrmBuildScratch g_srm_build_scratch;

unsigned srm_device_build_lists(std::vector<int> &send_counts, std::vector<int> &send_offsets,
                               std::vector<int> &aborted_ids, const SourceReachEntry *&device_outgoing,
                               double deadline, const TopTreeWalkNode *resident_top, long long &n_pairs,
                               SrmDeviceListTiming &timing, bool cache_admitted, bool allow_seed)
{
    double part_start = MPI_Wtime();
    if(!srm_device_build_available()) {return SRM_DEC_UNAVAILABLE;}
    ForcePublishedGpuTree tree{};
    if(!force_tree_published_gpu_view(tree)) {return SRM_DEC_TREE_VIEW;}
    const int *membership = gpu_topology_build_particle_topleaf();
    const int *sorted = tree.sorted_particles, *starts = tree.leaf_start, *counts = tree.leaf_count;
    const int *father = Father;
    const int np = NumPart, nl = NTopleaves;
    const int rank = ThisTask, nranks = NTask;
    const int ntop = NTopnodes;
    if(!starts || !counts || (np > 0 && (!membership || !sorted || !father || !g_covered))) {
        return SRM_DEC_MEMBERSHIP;
    }
    if(ntop <= 0 || (!resident_top && (int) g_top_walk.size() != ntop)) {return SRM_DEC_TREE_VIEW;}
    if(nl > (int) SRM_DEVICE_KEY_MASK || nranks > (1 << 22)) {return SRM_DEC_PAIRS_CAP;}

    const SrmExec exec;
    auto &top = g_srm_build_scratch.top;
    auto &leaves = g_srm_build_scratch.leaves;
    auto &member = g_srm_build_scratch.member;
    auto &max_test = g_srm_build_scratch.max_test;
    auto &leaf_counts = g_srm_build_scratch.leaf_counts;
    auto &leaf_offsets = g_srm_build_scratch.leaf_offsets;
    auto &wide_flags = g_srm_build_scratch.wide_flags;
    auto &leaf_visits = g_srm_build_scratch.leaf_visits;
    auto &status = g_srm_build_scratch.status;
    auto &rank_counts = g_srm_build_scratch.rank_counts;
    auto &merge_order = g_srm_build_scratch.merge_order;
    auto &own_leaves = g_srm_build_scratch.own_leaves;
    auto &out_meta = g_srm_build_scratch.out_meta;
    auto &aborted_dev = g_srm_build_scratch.aborted_dev;
    auto &spec_ctrl = g_srm_build_scratch.spec_ctrl;
    auto &subtasks = g_srm_build_scratch.subtasks;
    auto &dirty_flags = g_srm_build_scratch.dirty_flags;
    auto &combined_order = g_srm_build_scratch.combined_order;
    auto &tile_offsets = g_srm_build_scratch.tile_offsets;
    SrmBuildBuffer<uint64_t> pairs_compact;
    SrmWideBounds wide_bounds;
    SrmWideScratch wide_scratch;
    SrmBuildBuffer<uint64_t> pairs;
    SrmBuildBuffer<SourceReachEntry> bounds, retained;
    struct SrmScratchScopeGuard {
        const SrmExec &exec;
        SrmBuildBuffer<uint64_t> &pairs_compact, &pairs;
        SrmWideBounds &wide_bounds;
        SrmWideScratch &wide_scratch;
        SrmBuildBuffer<SourceReachEntry> &bounds, &retained;
        SrmScratchScopeGuard(const SrmExec &e, SrmBuildBuffer<uint64_t> &pc, SrmBuildBuffer<uint64_t> &p,
                             SrmWideBounds &wb, SrmWideScratch &ws,
                             SrmBuildBuffer<SourceReachEntry> &b, SrmBuildBuffer<SourceReachEntry> &r)
            : exec(e), pairs_compact(pc), pairs(p), wide_bounds(wb), wide_scratch(ws), bounds(b), retained(r)
        { ++g_srm_scratch_in_use_depth; }
        ~SrmScratchScopeGuard() {
            const bool need_transient = pairs_compact.data || pairs.data || wide_bounds.keys.data
                || wide_bounds.bounds.data || bounds.data || retained.data
                || wide_scratch.wide_of_leaf.data || wide_scratch.p_order.data
                || wide_scratch.hit_counts.data || wide_scratch.strip_offsets.data
                || wide_scratch.p_keys.data || wide_scratch.strip_keys.data
                || wide_scratch.particles.data || wide_scratch.boxes.data;
            const bool over_cap = g_srm_build_scratch.total_bytes() > srm_scratch_retain_cap_bytes();
            if(need_transient || over_cap) {
                if(Kokkos::is_initialized() && !Kokkos::is_finalized()) {
                    try {exec.fence("srm_build_bulk_release");}
                    catch(...) {gizmo_fatal_fast_exit(90009201, "SRM build bulk release fence failed");}
                }
                pairs_compact.release_unfenced();
                pairs.release_unfenced();
                wide_bounds.keys.release_unfenced();
                wide_bounds.bounds.release_unfenced();
                wide_scratch.release_all_unfenced();
                bounds.release_unfenced();
                retained.release_unfenced();
                if(over_cap) {g_srm_build_scratch.release_all_unfenced();}
            }
            --g_srm_scratch_in_use_depth;
        }
    } scratch_guard(exec, pairs_compact, pairs, wide_bounds, wide_scratch, bounds, retained);
    /* Declared AFTER scratch_guard so any early return/exception fences in-flight
     * async pinned DMAs before scratch_guard releases transient HBM. */
    SrmPinnedCursor pin(exec);
    const SrmBuildCompletion complete{exec, deadline};
    unsigned stage = SRM_DEC_INIT;
    const auto decline = [&]() -> unsigned {return complete.expired() ? SRM_DEC_DEADLINE : stage;};
    try {
        if(complete.expired()) {return SRM_DEC_DEADLINE;}
        if((!resident_top && !top.reserve(ntop, "srm_top")) || !leaves.reserve(nl, "srm_leaves") ||
           !member.reserve(np, "srm_members") || !max_test.reserve(nl, "srm_max_test") ||
           !leaf_counts.reserve(nl, "srm_leaf_counts") || !leaf_offsets.reserve(nl, "srm_leaf_offsets") ||
           !wide_flags.reserve(nl, "srm_wide_flags") || !leaf_visits.reserve(nl, "srm_leaf_visits") ||
           !status.reserve(1, "srm_status") || !rank_counts.reserve(nranks, "srm_rank_counts") ||
           !out_meta.reserve(2, "srm_out_meta")) {return decline();}
        std::vector<SrmBuildLeaf> leaf_host(nl);
        for(int t = 0; t < nl; ++t) {
            const int off = DomainNodeIndex[t] - All.TreeNodeIndexBase;
            if(off < 0 || off >= ntop) {return SRM_DEC_TREE_VIEW;}
            leaf_host[t] = {off, DomainTask[t], g_widen_allowed[t], g_growth_allowed[t]};
        }
        auto &cache = g_srm_contributions;
        const auto layout = particle_arena::layout_stamp().generation;
        const auto tick = All.Ti_Current;
        bool reuse = cache_admitted && cache.resident_top == (resident_top != nullptr);
        timing.reuse_probed = cache_admitted;
        cache.valid = cache.packed = false;
        for(int t = 0; reuse && t < nl; ++t) {
            reuse = cache.leaves[t].node == leaf_host[t].node && cache.leaves[t].owner == leaf_host[t].owner;
        }
        // A same-tick refresh is only possible when force_update_hmax() has not yet
        // run since source_reach_map_build() (allow_seed). Once consumed, keep no seed.
        const bool may_seed = allow_seed && g_tree_ti == tick && All.TotNumPart > 0
            && (long long) GlobNumForceUpdate * SRM_STALE_REFRESH_ACTIVE_INV_FRAC >= (long long) All.TotNumPart;
        timing.seed_offered = may_seed;
        const bool capture = (reuse || may_seed) && cache.fits(np, ntop, reuse ? cache.n_entries : 0)
            && cache.members.reserve(np, "srm_contribution_members")
            && cache.top.reserve(ntop, "srm_contribution_top");
        if(!capture) {cache.release();}
        reuse = reuse && capture && dirty_flags.reserve((size_t)nl + 1, "srm_contribution_dirty")
            && retained.reserve(cache.n_entries, "srm_contribution_retained");
        timing.reuse_declined = cache_admitted && !reuse;
        if(reuse) {
            for(int t = 0; t < nl; ++t) {leaf_host[t].excluded = cache.leaves[t].excluded;}
        }
        const size_t init_pin_bytes = (!resident_top ? (size_t) ntop * sizeof(TopTreeWalkNode) : 0ULL)
                                    + (size_t) nl * sizeof(SrmBuildLeaf)
                                    + g_own.size() * sizeof(int)
                                    + 6ULL * sizeof(unsigned long long) + sizeof(int) + 256ULL;
        pin.reserve_total(init_pin_bytes);
        if((!resident_top && !pin.upload(top.data, g_top_walk.data(), (size_t) ntop))
           || !pin.upload(leaves.data, leaf_host.data(), (size_t) nl)) {return decline();}

        stage = SRM_DEC_MEMBER;
        GIZMO_GPU_ENSURE_ALL_FRESH();
        const auto *leaf_data = leaves.data;
        const SrmDeviceCandidates walk{resident_top ? resident_top : top.data, leaf_data, max_test.data, rank, ntop};
        auto *d_mem = member.data;
        auto *d_error = status.data;
        auto *d_max = max_test.data;
        auto *d_counts = leaf_counts.data;
        auto *d_offsets = leaf_offsets.data;
        auto *d_wide = wide_flags.data;
        auto *d_visits = leaf_visits.data;
        auto *d_rank_counts = rank_counts.data;
        auto *covered = g_covered;
        const auto *pp = P;
        const integertime ti = All.Ti_Current;
        const double max_radius = All.MaxKernelRadius, scale = g_scale_max;
        auto *proof = capture ? cache.members.data : nullptr;
        int *dirty = reuse ? dirty_flags.data : nullptr;
        if(reuse) {
            Kokkos::deep_copy(exec, SrmBuildView<int>(dirty, (size_t)nl + 1), 0);
            const auto *prior_top = cache.top.data;
            Kokkos::parallel_for("srm_validate_contribution_top", SrmRange(exec, 0, ntop), KOKKOS_LAMBDA(int node) {
                if(!srm_same_contribution_top(prior_top[node], walk.top[node])) {
                    Kokkos::atomic_exchange(&dirty[nl], 1);
                }
            });
            Kokkos::parallel_for("srm_excluded_contributions", SrmRange(exec, 0, nl), KOKKOS_LAMBDA(int leaf) {
                dirty[leaf] = leaf_data[leaf].excluded;
            });
        }
        Kokkos::deep_copy(exec, SrmBuildView<int>(d_error, 1), 0);
        Kokkos::deep_copy(exec, SrmBuildView<int>(d_rank_counts, nranks), 0);
        Kokkos::deep_copy(exec, SrmBuildView<double>(d_max, nl), -1.0);
        Kokkos::parallel_for("srm_member_inputs", SrmRange(exec, 0, np), KOKKOS_LAMBDA(int p) {
            covered[p] = -1.0f;
            d_mem[p].test = -1.0;
            if(father[p] < 0 || !(pp[p].Mass > 0)) {
                if(proof) {srm_update_contribution_member(proof, dirty, p, {});}
                return;
            }
            const int t = membership[p], type = pp[p].Type;
            /* Whole-tree publication requires owned attachments for live local members. */
            if(t < 0 || t >= nl || type < 0 || type >= 6 || leaf_data[t].owner != rank) {
                Kokkos::atomic_exchange(d_error, 1);
                return;
            }
            if(pp[p].Ti_current != ti) {
                Kokkos::atomic_exchange(d_error, 1);
                return;
            }
            const SrmBuildLeaf &leaf = leaf_data[t];
            const double h = SOURCE_REACH_RADIUS_MARGIN * force_hmax_per_type_radius(pp[p], max_radius);
            int invalid = 0;
            const double grown = aggregate_radius_bound(h, leaf.growth, 1.0, max_radius, &invalid);
            const double test = scale * srm_device_grown_reach(grown) + leaf.widen;
            if(invalid || !Kokkos::isfinite(test) || test < 0.0 ||
               !Kokkos::isfinite((double) pp[p].Pos[0]) || !Kokkos::isfinite((double) pp[p].Pos[1]) || !Kokkos::isfinite((double) pp[p].Pos[2])) {
                Kokkos::atomic_exchange(d_error, 1);
                return;
            }
            covered[p] = srm_device_round(h, false);
            d_mem[p] = {test, srm_device_round(h, true)};
            if(proof) {
                const auto &part = pp[p];
                const SrmContributionMember current{part.ID, part.ID_child_number, part.ID_generation, t, type,
                    {(double)part.Pos[0], (double)part.Pos[1], (double)part.Pos[2]}, test, d_mem[p].reach};
                srm_update_contribution_member(proof, dirty, p, current);
            }
            Kokkos::atomic_max(&d_max[t], test);
        });
        // Host phase boundaries add no device wait. Any queued work is
        // charged at the next existing completion boundary.
        int n_retained = 0;
        if(reuse) {
            const auto *previous = cache.entries.data;
            auto *selected = retained.data;
            Kokkos::parallel_scan("srm_filter_contribution_cache", SrmRange(exec, 0, cache.n_entries),
                KOKKOS_LAMBDA(int i, int &sum, bool final) {
                    const auto &e = previous[i];
                    if(dirty[nl] || dirty[e.t_leaf]) {return;}
                    if(final) {selected[sum] = e;}
                    ++sum;
                }, n_retained);
            if(!complete("srm_filter_contribution_cache", cache.n_entries)) {return decline();}
            pin.disarm();
            if(!n_retained || 2LL * n_retained < cache.n_entries) {
                timing.reuse_declined = true;
                n_retained = 0;
            }
        }
        timing.reused = n_retained;
        timing.finish(timing.gather_cover, part_start);

        /* OTH-03 cooperative wavefront-parallel top-tree candidate enumeration over ONLY this
         * rank's owned top-leaves (~953 on 16N CAAR vs 122,011 total), eliminating 99.2% idle
         * threads and single-leaf GPU/MPI skew. Adaptive batching (max_pop = (STK_CAP-top)/7)
         * bounds the LIFO stack to <= 7*depth+1 so broad near-field leaves never overflow LDS.
         * Speculative 1-pass pair write avoids the 2nd top-tree walk whenever n_wide == 0 and
         * the pre-reserved pair buffer fits; Kokkos::sort canonicalizes output order identically. */
        static size_t g_srm_prev_pairs_hw = 0;
        const int n_own = (int) g_own.size();
        std::vector<int> own_leaf_host((size_t) n_own);
        for(int k = 0; k < n_own; ++k) {own_leaf_host[(size_t) k] = g_own[(size_t) k].leaf;}
        if(n_own > 0 && (!own_leaves.reserve((size_t) n_own, "srm_own_leaves") ||
           !aborted_dev.reserve((size_t) n_own, "srm_aborted_ids") ||
           !pin.upload(own_leaves.data, own_leaf_host.data(), (size_t) n_own))) {
            return decline();
        }
        if(!spec_ctrl.reserve(5, "srm_spec_ctrl")) {return decline();}
        Kokkos::deep_copy(exec, SrmBuildView<int>(d_counts, nl), 0);
        Kokkos::deep_copy(exec, SrmBuildView<int>(d_wide, nl), 0);
        Kokkos::deep_copy(exec, SrmBuildView<int>(d_visits, nl), 0);
        Kokkos::deep_copy(exec, SrmBuildView<unsigned long long>(spec_ctrl.data, 5), 0ULL);

        /* Reserve speculative pairs buffer ONCE before Pass 1, admitting its sort workspace
         * up front so the 1-pass fast path never frees/reallocates pairs after Pass 1.
         * Skip speculative pre-sizing on cache-reuse steps (n_retained > 0) to keep O(N_dirty)
         * scaling, and decay the high-water mark gently on smaller builds. */
        size_t spec_cap = 0;
        if(n_own > 0 && n_retained == 0) {
            const size_t min_cap = std::min((size_t) n_own * 128ULL, 262144ULL);
            const size_t grown = (g_srm_prev_pairs_hw > 0)
                ? (g_srm_prev_pairs_hw + g_srm_prev_pairs_hw / 4ULL + 4096ULL) : min_cap;
            const size_t want_cap = std::min(std::max(min_cap, grown), (size_t) INT_MAX);
            if(pairs.reserve(want_cap, "srm_candidate_pairs", want_cap * 2ULL * sizeof(uint64_t))) {
                spec_cap = want_cap;
            }
        }

#if defined(KOKKOS_ENABLE_HIP)
        constexpr int SRM_WALK_TEAM_SIZE = 64;
#elif defined(KOKKOS_ENABLE_CUDA)
        constexpr int SRM_WALK_TEAM_SIZE = 32;
#else
        constexpr int SRM_WALK_TEAM_SIZE = 1;
#endif
        constexpr int SRM_WALK_STK_CAP = 1024;
        constexpr int SRM_WALK_SCRATCH_INTS = SRM_WALK_STK_CAP + 3 * 64 + 16;
        constexpr size_t SRM_SUBTASK_CAP = 262144ULL;
        const int walk_team_size = gizmo_gpu_default_space_is_host() ? 1 : SRM_WALK_TEAM_SIZE;
        size_t subtask_cap = 0;
        if(n_own > 0 && walk_team_size > 1 && subtasks.reserve(SRM_SUBTASK_CAP, "srm_walk_subtasks")) {
            subtask_cap = SRM_SUBTASK_CAP;
        }
        using WalkTeam = Kokkos::TeamPolicy<SrmExec>;
        using WalkScratch = Kokkos::View<int *, typename SrmExec::scratch_memory_space, Kokkos::MemoryUnmanaged>;

        if(n_own > 0) {
            const int *d_own = own_leaves.data;
            uint64_t *d_pairs_spec = (spec_cap > 0) ? pairs.data : nullptr;
            uint64_t *d_subtasks = (subtask_cap > 0) ? subtasks.data : nullptr;
            unsigned long long *d_ctrl = spec_ctrl.data;
            const size_t spec_cap_l = spec_cap;
            const size_t subtask_cap_l = subtask_cap;
            const auto walk_policy = WalkTeam(exec, n_own, walk_team_size)
                .set_scratch_size(0, Kokkos::PerTeam(WalkScratch::shmem_size(SRM_WALK_SCRATCH_INTS)));
            Kokkos::parallel_for("srm_count_candidates", walk_policy,
                                 KOKKOS_LAMBDA(const WalkTeam::member_type &team) {
                const int t = d_own[team.league_rank()];
                if(n_retained && !dirty[t]) {return;}
                const double reach = walk.max_test[t];
                if(reach < 0.0) {return;}
                if(walk_team_size == 1) {
                    const int count = walk.walk(t, nullptr);
                    if(count < 0 || (count > 0 && (counts[t] <= 0 || starts[t] < 0 || starts[t] > np - counts[t]))) {
                        Kokkos::atomic_exchange(d_error, 1);
                    } else if(count > SRM_DEVICE_WIDE_LEAF_CANDS) {
                        d_wide[t] = 1;
                    } else {
                        d_counts[t] = count;
                    }
                    Kokkos::atomic_exchange(&d_ctrl[2], 1ULL);
                    return;
                }
                const WalkScratch sh(team.team_scratch(0), SRM_WALK_SCRATCH_INTS);
                int *stk          = sh.data();
                int *lane_hits    = stk + SRM_WALK_STK_CAP;
                uint32_t *packed  = reinterpret_cast<uint32_t *>(lane_hits + 64);
                int *lane_node    = reinterpret_cast<int *>(packed + 64);
                int *meta         = lane_node + 64;
                const TopTreeWalkNode &src = walk.top[walk.leaves[t].node];
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    stk[0] = 0;
                    meta[0] = 1;  /* top */
                    meta[1] = 0;  /* team_hits */
                    meta[2] = 0;  /* team_visits */
                    meta[3] = 0;  /* stack overflow */
                    meta[4] = 0;  /* wide */
                    meta[5] = 0;  /* error */
                    meta[6] = -1; /* g_off (or -1 if overflow/disabled) */
                    meta[7] = 0;  /* spilled flag (1 if spilled to Stage 2) */
                    meta[8] = 0;  /* packed scan total */
                    meta[9] = -1; /* subtask reservation offset */
                });
                team.team_barrier();
                while(meta[0] > 0 && !meta[3] && !meta[4] && !meta[5] && !meta[7]) {
                    /* Adaptive Stage-1 split: shatter heavy leaves (visits >= 64, stack >= 32)
                     * into independent Stage-2 subtasks using a bounded CAS reservation so
                     * rejected reservations never inflate d_ctrl[3] or leave unwritten slots. */
                    if(d_subtasks && meta[2] >= 64 && meta[0] >= 32) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            const unsigned long long want = (unsigned long long) meta[0];
                            unsigned long long cur = Kokkos::atomic_load(&d_ctrl[3]);
                            while(cur <= subtask_cap_l && want <= subtask_cap_l - cur) {
                                const unsigned long long prev =
                                    Kokkos::atomic_compare_exchange(&d_ctrl[3], cur, cur + want);
                                if(prev == cur) {
                                    meta[9] = (int) cur;
                                    meta[7] = 1;
                                    break;
                                }
                                cur = prev;
                            }
                        });
                        team.team_barrier();
                        if(meta[7]) {
                            const int n_sp = meta[0];
                            const int s_off = meta[9];
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_sp), [&](int idx) {
                                d_subtasks[s_off + idx] = (uint64_t(uint32_t(t)) << 32) | uint64_t(uint32_t(stk[idx]));
                            });
                            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                                d_counts[t] = meta[1];
                                d_visits[t] = meta[2];
                            });
                            team.team_barrier();
                            break;
                        }
                    }
                    const int top = meta[0];
                    const int max_pop = (SRM_WALK_STK_CAP - top) / 7;
                    const int pop_cap = max_pop >= 1 ? max_pop : 1;
                    const int wcap = top < walk_team_size ? top : walk_team_size;
                    const int batch = wcap < pop_cap ? wcap : pop_cap;
                    const int base = top - batch;
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, walk_team_size), [&](int lane) {
                        lane_hits[lane] = -1;
                        lane_node[lane] = -1;
                        uint32_t word = 0u;
                        if(lane < batch) {
                            const int at = stk[base + lane];
                            if(at < 0 || at >= walk.ntop) {
                                word = (1u << 20);
                            } else {
                                const TopTreeWalkNode &dst = walk.top[at];
                                const double half = (double) dst.half_enclose + src.half_len;
                                const bool near = map_overlap(dst.center[0] - src.center[0], dst.center[1] - src.center[1],
                                                              dst.center[2] - src.center[2], half, half, half, reach);
                                if(near) {
                                    const int u = dst.leaf;
                                    if(u >= 0) {
                                        if(walk.leaves[u].owner != walk.own_rank) {
                                            lane_hits[lane] = u;
                                            word = (1u << 12);
                                        }
                                    } else {
                                        int nch = 0;
                                        int c = dst.next_rel;
                                        const int sib = dst.sib_rel;
                                        while(c >= 0 && c != sib) {
                                            if(c >= walk.ntop || nch >= 16) {nch = -1; break;}
                                            ++nch;
                                            c = walk.top[c].sib_rel;
                                        }
                                        if(nch < 0) {
                                            word = (1u << 20);
                                        } else if(nch > 0) {
                                            lane_node[lane] = at;
                                            word = (uint32_t) nch;
                                        }
                                    }
                                }
                            }
                        }
                        packed[lane] = word;
                    });
                    team.team_barrier();
                    /* Wavefront-parallel packed prefix scan: bits [0..11]=nch (<=1024),
                     * [12..19]=hits (<=64), [20..27]=err (<=64) — zero carry across fields. */
                    Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, walk_team_size),
                                          [&](const int lane, uint32_t &upd, const bool final) {
                        const uint32_t v = packed[lane];
                        if(final) {
                            packed[lane] = upd;
                            if(lane == walk_team_size - 1) {meta[8] = (int)(upd + v);}
                        }
                        upd += v;
                    });
                    team.team_barrier();
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        meta[2] += batch;
                        const uint32_t tot = (uint32_t) meta[8];
                        const int b_ch   = (int)(tot & 0xFFFu);
                        const int b_hits = (int)((tot >> 12) & 0xFFu);
                        const int b_err  = (int)((tot >> 20) & 0xFFu);
                        if(meta[2] > walk.ntop || b_err > 0) {meta[5] = 1; return;}
                        if(meta[1] + b_hits > SRM_DEVICE_WIDE_LEAF_CANDS) {meta[4] = 1; return;}
                        if(base + b_ch > SRM_WALK_STK_CAP) {meta[3] = 1; return;}
                        meta[0] = base + b_ch;
                        meta[1] += b_hits;
                        int g_off = -1;
                        if(b_hits > 0 && d_pairs_spec) {
                            const unsigned long long cur = Kokkos::atomic_fetch_add(&d_ctrl[0], (unsigned long long) b_hits);
                            if(cur <= spec_cap_l && (unsigned long long) b_hits <= spec_cap_l - cur) {
                                g_off = (int) cur;
                            } else {
                                Kokkos::atomic_exchange(&d_ctrl[1], 1ULL);
                            }
                        }
                        meta[6] = g_off;
                    });
                    team.team_barrier();
                    if(meta[3] || meta[4] || meta[5]) {break;}
                    const int g_off = meta[6];
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, walk_team_size), [&](int lane) {
                        if(lane >= batch) {return;}
                        const uint32_t off = packed[lane];
                        if(lane_hits[lane] >= 0 && g_off >= 0) {
                            const int hit_off = (int)((off >> 12) & 0xFFu);
                            d_pairs_spec[g_off + hit_off] = walk.key(t, lane_hits[lane]);
                        }
                        if(lane_node[lane] >= 0) {
                            int dst_pos = base + (int)(off & 0xFFFu);
                            const int at = lane_node[lane];
                            const int sib = walk.top[at].sib_rel;
                            for(int c = walk.top[at].next_rel; c >= 0 && c != sib; c = walk.top[c].sib_rel) {
                                stk[dst_pos++] = c;
                            }
                        }
                    });
                    team.team_barrier();
                }
                if(!meta[7]) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        int count = meta[1];
                        if(meta[5]) {
                            count = -1;
                        } else if(meta[4]) {
                            count = SRM_DEVICE_WIDE_LEAF_CANDS + 1;
                        } else if(meta[3]) {
                            Kokkos::atomic_exchange(&d_ctrl[2], 1ULL);
                            count = walk.walk(t, nullptr);
                        }
                        if(count < 0) {
                            Kokkos::atomic_exchange(d_error, 1);
                        } else if(count > SRM_DEVICE_WIDE_LEAF_CANDS) {
                            d_wide[t] = 1;
                        } else {
                            d_counts[t] = count;
                        }
                    });
                }
            });
            /* Check if Stage 1 spilled heavy-leaf subtrees into Stage 2. */
            if(subtask_cap > 0) {
                unsigned long long n_sub_ull = 0ULL;
                unsigned long long *h_nsub_pin = pin.download_async(d_ctrl + 3, 1);
                if(!complete("srm_count_candidates", n_own)) {return decline();}
                if(h_nsub_pin) {
                    n_sub_ull = h_nsub_pin[0];
                } else if(!gizmo_gpu_copy_from_device_staged(&n_sub_ull, d_ctrl + 3, sizeof(n_sub_ull))) {
                    pin.disarm();
                    return decline();
                }
                pin.disarm();
                if(n_sub_ull > subtask_cap) {return decline();}
                if(n_sub_ull > 0ULL) {
                    const int n_sub = (int) n_sub_ull;
                    const auto sub_policy = WalkTeam(exec, n_sub, walk_team_size)
                        .set_scratch_size(0, Kokkos::PerTeam(WalkScratch::shmem_size(SRM_WALK_SCRATCH_INTS)));
                    Kokkos::parallel_for("srm_count_candidates_subtasks", sub_policy,
                                         KOKKOS_LAMBDA(const WalkTeam::member_type &team) {
                        const uint64_t task = d_subtasks[team.league_rank()];
                        const int t = (int)(task >> 32);
                        const int start_node = (int)(task & 0xFFFFFFFFULL);
                        const double reach = walk.max_test[t];
                        if(reach < 0.0) {return;}
                        const WalkScratch sh(team.team_scratch(0), SRM_WALK_SCRATCH_INTS);
                        int *stk          = sh.data();
                        int *lane_hits    = stk + SRM_WALK_STK_CAP;
                        uint32_t *packed  = reinterpret_cast<uint32_t *>(lane_hits + 64);
                        int *lane_node    = reinterpret_cast<int *>(packed + 64);
                        int *meta         = lane_node + 64;
                        const TopTreeWalkNode &src = walk.top[walk.leaves[t].node];
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            stk[0] = start_node;
                            meta[0] = 1;  /* top */
                            meta[1] = 0;  /* unused (counts accumulated atomically per batch) */
                            meta[2] = 0;  /* visits before overflow */
                            meta[3] = 0;  /* stack overflow */
                            meta[4] = (Kokkos::atomic_load(&d_wide[t]) != 0) ? 1 : 0; /* wide */
                            meta[5] = 0;  /* error */
                            meta[6] = -1; /* g_off */
                            meta[7] = 0;
                            meta[8] = 0;  /* packed scan total */
                        });
                        team.team_barrier();
                        while(meta[0] > 0 && !meta[3] && !meta[4] && !meta[5]) {
                            const int top = meta[0];
                            const int max_pop = (SRM_WALK_STK_CAP - top) / 7;
                            const int pop_cap = max_pop >= 1 ? max_pop : 1;
                            const int wcap = top < walk_team_size ? top : walk_team_size;
                            const int batch = wcap < pop_cap ? wcap : pop_cap;
                            const int base = top - batch;
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, walk_team_size), [&](int lane) {
                                lane_hits[lane] = -1;
                                lane_node[lane] = -1;
                                uint32_t word = 0u;
                                if(lane < batch) {
                                    const int at = stk[base + lane];
                                    if(at < 0 || at >= walk.ntop) {
                                        word = (1u << 20);
                                    } else {
                                        const TopTreeWalkNode &dst = walk.top[at];
                                        const double half = (double) dst.half_enclose + src.half_len;
                                        const bool near = map_overlap(dst.center[0] - src.center[0], dst.center[1] - src.center[1],
                                                                      dst.center[2] - src.center[2], half, half, half, reach);
                                        if(near) {
                                            const int u = dst.leaf;
                                            if(u >= 0) {
                                                if(walk.leaves[u].owner != walk.own_rank) {
                                                    lane_hits[lane] = u;
                                                    word = (1u << 12);
                                                }
                                            } else {
                                                int nch = 0;
                                                int c = dst.next_rel;
                                                const int sib = dst.sib_rel;
                                                while(c >= 0 && c != sib) {
                                                    if(c >= walk.ntop || nch >= 16) {nch = -1; break;}
                                                    ++nch;
                                                    c = walk.top[c].sib_rel;
                                                }
                                                if(nch < 0) {
                                                    word = (1u << 20);
                                                } else if(nch > 0) {
                                                    lane_node[lane] = at;
                                                    word = (uint32_t) nch;
                                                }
                                            }
                                        }
                                    }
                                }
                                packed[lane] = word;
                            });
                            team.team_barrier();
                            Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, walk_team_size),
                                                  [&](const int lane, uint32_t &upd, const bool final) {
                                const uint32_t v = packed[lane];
                                if(final) {
                                    packed[lane] = upd;
                                    if(lane == walk_team_size - 1) {meta[8] = (int)(upd + v);}
                                }
                                upd += v;
                            });
                            team.team_barrier();
                            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                                if(Kokkos::atomic_load(&d_wide[t]) != 0) {meta[4] = 1; return;}
                                const uint32_t tot = (uint32_t) meta[8];
                                const int b_ch   = (int)(tot & 0xFFFu);
                                const int b_hits = (int)((tot >> 12) & 0xFFu);
                                const int b_err  = (int)((tot >> 20) & 0xFFu);
                                if(b_err > 0) {meta[5] = 1; return;}
                                if(base + b_ch > SRM_WALK_STK_CAP) {meta[3] = 1; return;}
                                const int prev_v = Kokkos::atomic_fetch_add(&d_visits[t], batch);
                                if(prev_v + batch > walk.ntop) {meta[5] = 1; return;}
                                if(b_hits > 0) {
                                    const int prev_c = Kokkos::atomic_fetch_add(&d_counts[t], b_hits);
                                    if(prev_c + b_hits > SRM_DEVICE_WIDE_LEAF_CANDS) {
                                        Kokkos::atomic_exchange(&d_wide[t], 1);
                                        meta[4] = 1;
                                        return;
                                    }
                                }
                                meta[0] = base + b_ch;
                                int g_off = -1;
                                if(b_hits > 0 && d_pairs_spec) {
                                    const unsigned long long cur = Kokkos::atomic_fetch_add(&d_ctrl[0], (unsigned long long) b_hits);
                                    if(cur <= spec_cap_l && (unsigned long long) b_hits <= spec_cap_l - cur) {
                                        g_off = (int) cur;
                                    } else {
                                        Kokkos::atomic_exchange(&d_ctrl[1], 1ULL);
                                    }
                                }
                                meta[6] = g_off;
                            });
                            team.team_barrier();
                            if(meta[3] || meta[4] || meta[5]) {break;}
                            const int g_off = meta[6];
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, walk_team_size), [&](int lane) {
                                if(lane >= batch) {return;}
                                const uint32_t off = packed[lane];
                                if(lane_hits[lane] >= 0 && g_off >= 0) {
                                    const int hit_off = (int)((off >> 12) & 0xFFu);
                                    d_pairs_spec[g_off + hit_off] = walk.key(t, lane_hits[lane]);
                                }
                                if(lane_node[lane] >= 0) {
                                    int dst_pos = base + (int)(off & 0xFFFu);
                                    const int at = lane_node[lane];
                                    const int sib = walk.top[at].sib_rel;
                                    for(int c = walk.top[at].next_rel; c >= 0 && c != sib; c = walk.top[c].sib_rel) {
                                        stk[dst_pos++] = c;
                                    }
                                }
                            });
                            team.team_barrier();
                        }
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            if(meta[5]) {
                                Kokkos::atomic_exchange(d_error, 1);
                            } else if(meta[3] && Kokkos::atomic_load(&d_wide[t]) == 0) {
                                /* Remaining stack entries stk[0..meta[0]-1] are disjoint unvisited
                                 * subtrees (the overflow batch aborted before touching d_counts/d_visits).
                                 * Walk each subtree serially bounded by top[node].sib_rel. */
                                Kokkos::atomic_exchange(&d_ctrl[2], 1ULL);
                                const int rem_n = meta[0];
                                int extra_hits = 0, extra_visits = 0;
                                bool sub_err = false, sub_wide = false;
                                for(int s = 0; s < rem_n && !sub_err && !sub_wide; ++s) {
                                    const int nd = stk[s];
                                    if(nd < 0 || nd >= walk.ntop) {sub_err = true; break;}
                                    const int stop_sib = walk.top[nd].sib_rel;
                                    int sv = 0;
                                    const int sh_c = walk.walk_subtree(t, nd, stop_sib,
                                        SRM_DEVICE_WIDE_LEAF_CANDS - extra_hits,
                                        walk.ntop - extra_visits, &sv);
                                    extra_visits += sv;
                                    if(sh_c < 0) {sub_err = true;}
                                    else if(extra_hits + sh_c > SRM_DEVICE_WIDE_LEAF_CANDS) {sub_wide = true;}
                                    else {extra_hits += sh_c;}
                                }
                                if(sub_err) {
                                    Kokkos::atomic_exchange(d_error, 1);
                                } else {
                                    const int prev_v = Kokkos::atomic_fetch_add(&d_visits[t], extra_visits);
                                    if(prev_v + extra_visits > walk.ntop) {
                                        Kokkos::atomic_exchange(d_error, 1);
                                    } else if(sub_wide) {
                                        Kokkos::atomic_exchange(&d_wide[t], 1);
                                    } else if(extra_hits > 0) {
                                        const int prev_c = Kokkos::atomic_fetch_add(&d_counts[t], extra_hits);
                                        if(prev_c + extra_hits > SRM_DEVICE_WIDE_LEAF_CANDS) {
                                            Kokkos::atomic_exchange(&d_wide[t], 1);
                                        }
                                    }
                                }
                            }
                        });
                    });
                }
            }
        }
        // Each field fits in the scan total: both the leaf and destination
        // indices use 21 bits. Fuse wide-leaf normalization (zeroing partial
        // wide counts so srm_write_candidates never overruns) and member range
        // validation with the normal scan. Write total into d_ctrl[4] on device
        // so candidate_totals + d_error + spec_ctrl[0..3] share 1 pinned fence.
        constexpr long long wide_unit = 1LL << (2 * SRM_DEVICE_KEY_BITS);
        unsigned long long *d_ctrl_all = spec_ctrl.data;
        Kokkos::parallel_scan("srm_scan_candidates", SrmRange(exec, 0, nl),
                              KOKKOS_LAMBDA(int t, long long &sum, bool final) {
            const int is_wide = d_wide[t] != 0 ? 1 : 0;
            const int cnt = is_wide ? 0 : d_counts[t];
            const long long term = (long long) cnt + (long long) is_wide * wide_unit;
            if(final) {
                if(is_wide) {
                    d_counts[t] = 0;
                } else if(cnt > 0 && (counts[t] <= 0 || starts[t] < 0 || starts[t] > np - counts[t])) {
                    Kokkos::atomic_exchange(d_error, 1);
                }
                d_offsets[t] = (sum & (wide_unit - 1)) <= INT_MAX ? (int) (sum & (wide_unit - 1)) : 0;
                if(t == nl - 1) {
                    d_ctrl_all[4] = (unsigned long long)(sum + term);
                }
            }
            sum += term;
        });
        int error = 0;
        unsigned long long h_ctrl_all[5] = {0, 0, 0, 0, 0};
        int *h_err_pin = pin.download_async(d_error, 1);
        unsigned long long *h_ctrl_pin = pin.download_async(d_ctrl_all, 5);
        if(!complete("srm_scan_candidates", n_own > 0 ? n_own : nl)) {return decline();}
        if(h_err_pin) {
            error = h_err_pin[0];
        } else if(!gizmo_gpu_copy_from_device_staged(&error, d_error, sizeof(error))) {
            pin.disarm();
            return decline();
        }
        if(h_ctrl_pin) {
            memcpy(h_ctrl_all, h_ctrl_pin, sizeof(h_ctrl_all));
        } else if(!gizmo_gpu_copy_from_device_staged(h_ctrl_all, d_ctrl_all, sizeof(h_ctrl_all))) {
            pin.disarm();
            return decline();
        }
        pin.disarm();
        if(error) {return decline();}
        const long long candidate_totals = (long long) h_ctrl_all[4];
        const unsigned long long *h_ctrl = h_ctrl_all;
        const int n_wide = candidate_totals / wide_unit;
        n_pairs = candidate_totals & (wide_unit - 1);
        const int n_normal = n_pairs <= INT_MAX ? (int) n_pairs : 0;
        timing.finish(timing.candidate_enum, part_start);
        if(n_pairs > INT_MAX) {return SRM_DEC_PAIRS_CAP;}
        if(complete.expired()) {return SRM_DEC_DEADLINE;}
        if(n_retained == 0) {
            const size_t cur_n = (n_normal > 0) ? (size_t) n_normal : (size_t) 0;
            g_srm_prev_pairs_hw = std::max(cur_n, g_srm_prev_pairs_hw - g_srm_prev_pairs_hw / (size_t) 8);
        }
        if(n_normal == 0 && n_wide == 0 && n_retained == 0) {
            device_outgoing = nullptr;
            return 0;
        }
        bool fast_pairs_ready = (n_normal > 0 && spec_cap > 0 && n_wide == 0 &&
                                 h_ctrl[1] == 0ULL && h_ctrl[2] == 0ULL &&
                                 h_ctrl[0] == (unsigned long long) n_normal &&
                                 (size_t) n_normal <= pairs.capacity);
        const bool pairs_already_admitted = (n_normal > 0 && spec_cap >= (size_t) n_normal &&
                                             (size_t) n_normal <= pairs.capacity);
        /* When n_wide > 0 and speculative pairs never overflowed or fell back serially,
         * filter out partial wide-leaf entries via 1-pass bounded parallel_scan instead of
         * discarding all speculative pairs and re-running the 2nd top-tree walk. */
        if(!fast_pairs_ready && n_normal > 0 && n_wide > 0 && spec_cap > 0 &&
           h_ctrl[1] == 0ULL && h_ctrl[2] == 0ULL &&
           h_ctrl[0] >= (unsigned long long) n_normal &&
           h_ctrl[0] <= (unsigned long long) pairs.capacity &&
           h_ctrl[0] <= (unsigned long long) INT_MAX &&
           pairs_compact.reserve((size_t) n_normal, "srm_pairs_compact")) {
            const int n_spec = (int) h_ctrl[0];
            const uint64_t *d_spec_in = pairs.data;
            uint64_t *d_comp_out = pairs_compact.data;
            int n_compacted = 0;
            Kokkos::parallel_scan("srm_compact_spec_pairs", SrmRange(exec, 0, n_spec),
                KOKKOS_LAMBDA(int i, int &sum, bool final) {
                    const uint64_t k = d_spec_in[i];
                    const int src_leaf = srm_device_source(k);
                    if(src_leaf < 0 || src_leaf >= nl || d_wide[src_leaf] != 0) {return;}
                    if(final && sum < n_normal) {d_comp_out[sum] = k;}
                    ++sum;
                }, n_compacted);
            if(complete("srm_compact_spec_pairs", n_spec) && n_compacted == n_normal) {
                Kokkos::deep_copy(exec, SrmBuildView<uint64_t>(pairs.data, (size_t) n_normal),
                                  SrmBuildView<const uint64_t>(d_comp_out, (size_t) n_normal));
                fast_pairs_ready = true;
            }
        }
        /* Each reserve checks current HBM headroom. When pairs + sort workspace were already
         * admitted before Pass 1 (fast path OR slow path with n_normal <= spec_cap), reuse
         * pairs without releasing/reallocating. */
        stage = SRM_DEC_PAIRS_ALLOC;
        if(!tile_offsets.reserve((size_t) n_pairs, "srm_tile_offsets") ||
           !bounds.reserve((size_t) n_pairs, "srm_candidate_bounds") ||
           (!fast_pairs_ready && !pairs_already_admitted &&
            !pairs.reserve((size_t) n_pairs, "srm_candidate_pairs", (size_t) n_pairs * 2 * sizeof(uint64_t)))) {return decline();}
        stage = SRM_DEC_TILE;
        auto *d_pairs = pairs.data;
        auto *d_tiles = tile_offsets.data;
        auto *d_bounds = bounds.data;
        if(n_normal > 0) {
            if(!fast_pairs_ready) {
                if(walk_team_size == 1 || n_own == 0) {
                    Kokkos::parallel_for("srm_write_candidates", SrmRange(exec, 0, nl), KOKKOS_LAMBDA(int t) {
                        if(!d_wide[t] && d_counts[t] > 0) {walk.walk(t, d_pairs + d_offsets[t]);}
                    });
                } else {
                    const int *d_own = own_leaves.data;
                    const auto write_policy = WalkTeam(exec, n_own, walk_team_size)
                        .set_scratch_size(0, Kokkos::PerTeam(WalkScratch::shmem_size(SRM_WALK_SCRATCH_INTS)));
                    Kokkos::parallel_for("srm_write_candidates", write_policy,
                                         KOKKOS_LAMBDA(const WalkTeam::member_type &team) {
                        const int t = d_own[team.league_rank()];
                        if(d_wide[t] || d_counts[t] <= 0) {return;}
                        const double reach = walk.max_test[t];
                        if(reach < 0.0) {return;}
                        const WalkScratch sh(team.team_scratch(0), SRM_WALK_SCRATCH_INTS);
                        int *stk          = sh.data();
                        int *lane_hits    = stk + SRM_WALK_STK_CAP;
                        uint32_t *packed  = reinterpret_cast<uint32_t *>(lane_hits + 64);
                        int *lane_node    = reinterpret_cast<int *>(packed + 64);
                        int *meta         = lane_node + 64;
                        const TopTreeWalkNode &src = walk.top[walk.leaves[t].node];
                        uint64_t *out_keys = d_pairs + d_offsets[t];
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            stk[0] = 0;
                            meta[0] = 1; meta[1] = 0; meta[2] = 0; meta[3] = 0; meta[4] = 0; meta[5] = 0; meta[6] = 0; meta[7] = 0; meta[8] = 0;
                        });
                        team.team_barrier();
                        while(meta[0] > 0 && !meta[3] && !meta[5]) {
                            const int top = meta[0];
                            const int max_pop = (SRM_WALK_STK_CAP - top) / 7;
                            const int pop_cap = max_pop >= 1 ? max_pop : 1;
                            const int wcap = top < walk_team_size ? top : walk_team_size;
                            const int batch = wcap < pop_cap ? wcap : pop_cap;
                            const int base = top - batch;
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, walk_team_size), [&](int lane) {
                                lane_hits[lane] = -1;
                                lane_node[lane] = -1;
                                uint32_t word = 0u;
                                if(lane < batch) {
                                    const int at = stk[base + lane];
                                    if(at < 0 || at >= walk.ntop) {
                                        word = (1u << 20);
                                    } else {
                                        const TopTreeWalkNode &dst = walk.top[at];
                                        const double half = (double) dst.half_enclose + src.half_len;
                                        const bool near = map_overlap(dst.center[0] - src.center[0], dst.center[1] - src.center[1],
                                                                      dst.center[2] - src.center[2], half, half, half, reach);
                                        if(near) {
                                            const int u = dst.leaf;
                                            if(u >= 0) {
                                                if(walk.leaves[u].owner != walk.own_rank) {
                                                    lane_hits[lane] = u;
                                                    word = (1u << 12);
                                                }
                                            } else {
                                                int nch = 0;
                                                int c = dst.next_rel;
                                                const int sib = dst.sib_rel;
                                                while(c >= 0 && c != sib) {
                                                    if(c >= walk.ntop || nch >= 16) {nch = -1; break;}
                                                    ++nch;
                                                    c = walk.top[c].sib_rel;
                                                }
                                                if(nch < 0) {
                                                    word = (1u << 20);
                                                } else if(nch > 0) {
                                                    lane_node[lane] = at;
                                                    word = (uint32_t) nch;
                                                }
                                            }
                                        }
                                    }
                                }
                                packed[lane] = word;
                            });
                            team.team_barrier();
                            Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, walk_team_size),
                                                  [&](const int lane, uint32_t &upd, const bool final) {
                                const uint32_t v = packed[lane];
                                if(final) {
                                    packed[lane] = upd;
                                    if(lane == walk_team_size - 1) {meta[8] = (int)(upd + v);}
                                }
                                upd += v;
                            });
                            team.team_barrier();
                            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                                meta[2] += batch;
                                const uint32_t tot = (uint32_t) meta[8];
                                const int b_ch   = (int)(tot & 0xFFFu);
                                const int b_hits = (int)((tot >> 12) & 0xFFu);
                                const int b_err  = (int)((tot >> 20) & 0xFFu);
                                if(meta[2] > walk.ntop || b_err > 0) {meta[5] = 1; return;}
                                if(base + b_ch > SRM_WALK_STK_CAP) {meta[3] = 1; return;}
                                meta[0] = base + b_ch;
                                meta[6] = meta[1];
                                meta[1] += b_hits;
                                meta[7] = b_hits;
                            });
                            team.team_barrier();
                            if(meta[3] || meta[5]) {break;}
                            const int w_off = meta[6];
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, walk_team_size), [&](int lane) {
                                if(lane >= batch) {return;}
                                const uint32_t off = packed[lane];
                                if(lane_hits[lane] >= 0) {
                                    const int hit_off = (int)((off >> 12) & 0xFFu);
                                    out_keys[w_off + hit_off] = walk.key(t, lane_hits[lane]);
                                }
                                if(lane_node[lane] >= 0) {
                                    int dst_pos = base + (int)(off & 0xFFFu);
                                    const int at = lane_node[lane];
                                    const int sib = walk.top[at].sib_rel;
                                    for(int c = walk.top[at].next_rel; c >= 0 && c != sib; c = walk.top[c].sib_rel) {
                                        stk[dst_pos++] = c;
                                    }
                                }
                            });
                            team.team_barrier();
                        }
                        if(meta[5]) {
                            Kokkos::atomic_exchange(d_error, 1);
                        } else if(meta[3]) {
                            Kokkos::single(Kokkos::PerTeam(team), [&]() {walk.walk(t, out_keys);});
                        }
                    });
                }
            }
            Kokkos::sort(exec, SrmBuildView<uint64_t>(d_pairs, (size_t) n_pairs));
            long long n_tiles = 0;
            Kokkos::parallel_scan("srm_scan_tiles", SrmRange(exec, 0, n_normal),
                                  KOKKOS_LAMBDA(int i, long long &sum, bool final) {
                if(final) {d_tiles[i] = sum;}
                const int t = srm_device_source(d_pairs[i]);
                const long long count = counts[t];
                sum += (count + SRM_DEVICE_TILE - 1) / SRM_DEVICE_TILE;
            }, n_tiles);
            /* Host-scalar parallel_scan already synchronizes exec; avoid redundant 2nd fence. */
            if(gizmo_gpu_check_last_error("srm_scan_tiles", n_normal, -1, false) != 0 || complete.expired()) {return decline();}
            /* Kokkos HIP requires league_size < maxGridSize[0]. */
            if(n_tiles >= INT_MAX) {return SRM_DEC_TILES_CAP;}
            Kokkos::parallel_for("srm_init_envelopes", SrmRange(exec, 0, n_normal), KOKKOS_LAMBDA(int i) {
                srm_init_bound(d_bounds[i], d_pairs[i]);
            });
            /* On 64-lane HIP wavefronts, pack 2 independent 32-particle tiles per 64-lane team
             * so both half-wavefronts stay active even for small leaves (counts[t] <= 32). */
#if defined(KOKKOS_ENABLE_HIP)
            constexpr int SRM_TILES_PER_TEAM_DEV = 2;
#else
            constexpr int SRM_TILES_PER_TEAM_DEV = 1;
#endif
            const int tiles_per_team = gizmo_gpu_default_space_is_host() ? 1 : SRM_TILES_PER_TEAM_DEV;
            const int team_lanes = tiles_per_team * SRM_DEVICE_TILE;
            const int team_size = gizmo_gpu_default_space_is_host() ? 1 : team_lanes;
            const long long n_teams_ll = (n_tiles + tiles_per_team - 1) / tiles_per_team;
            using TileTeam = Kokkos::TeamPolicy<SrmExec>;
            using TileScratch = Kokkos::View<float *[12][SRM_DEVICE_TILE], Kokkos::LayoutRight,
                                             typename SrmExec::scratch_memory_space,
                                             Kokkos::MemoryUnmanaged>;
            using TileLoScratch = Kokkos::View<int *, typename SrmExec::scratch_memory_space,
                                               Kokkos::MemoryUnmanaged>;
            const auto tile_policy = TileTeam(exec, (int) n_teams_ll, team_size)
                                     .set_scratch_size(0, Kokkos::PerTeam(
                                         TileScratch::shmem_size(tiles_per_team) +
                                         TileLoScratch::shmem_size(tiles_per_team)));
            Kokkos::parallel_for("srm_tile_envelopes", tile_policy, KOKKOS_LAMBDA(const TileTeam::member_type &team) {
                const TileScratch tile(team.team_scratch(0), tiles_per_team);
                const TileLoScratch tile_lo(team.team_scratch(0), tiles_per_team);
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, team_lanes), [&](int tid) {
                    const int h = tid / SRM_DEVICE_TILE;
                    const int lane = tid - h * SRM_DEVICE_TILE;
                    for(int d = 0; d < 3; ++d) {tile(h, d, lane) = INFINITY; tile(h, d + 3, lane) = -INFINITY;}
                    for(int k = 0; k < 6; ++k) {tile(h, k + 6, lane) = -1.0f;}
                    const long long ti_idx = (long long) team.league_rank() * tiles_per_team + h;
                    if(ti_idx >= n_tiles) {
                        if(lane == 0) {tile_lo(h) = -1;}
                        return;
                    }
                    int lo = 0, hi = n_normal;
                    while(lo + 1 < hi) {
                        const int mid = lo + (hi - lo) / 2;
                        if(d_tiles[mid] <= ti_idx) {lo = mid;} else {hi = mid;}
                    }
                    if(lane == 0) {tile_lo(h) = lo;}
                    const auto &e = d_bounds[lo];
                    const int t = e.t_leaf, u = e.u_leaf;
                    const auto &src = walk.top[walk.leaves[t].node], &dst = walk.top[walk.leaves[u].node];
                    const int offset = (int) (ti_idx - d_tiles[lo]) * SRM_DEVICE_TILE;
                    const int first = starts[t] + offset;
                    const int remaining = counts[t] - offset;
                    if(lane >= remaining) {return;}
                    const int p = sorted[first + lane];
                    if(p < 0 || p >= np) {Kokkos::atomic_exchange(d_error, 1); return;}
                    const auto &m = d_mem[p];
                    if(m.test < 0) {return;}
                    if(membership[p] != t) {Kokkos::atomic_exchange(d_error, 1); return;}
                    const double x = pp[p].Pos[0], y = pp[p].Pos[1], z = pp[p].Pos[2];
                    const double hh = dst.half_len;
                    if(!map_overlap(dst.center[0] - x, dst.center[1] - y, dst.center[2] - z, hh, hh, hh, m.test)) {return;}
                    double dx = x - src.center[0], dy = y - src.center[1], dz = z - src.center[2];
                    nearest_image(dx, dy, dz);
                    tile(h, 0, lane) = srm_device_round(dx, false); tile(h, 3, lane) = srm_device_round(dx, true);
                    tile(h, 1, lane) = srm_device_round(dy, false); tile(h, 4, lane) = srm_device_round(dy, true);
                    tile(h, 2, lane) = srm_device_round(dz, false); tile(h, 5, lane) = srm_device_round(dz, true);
                    tile(h, 6 + pp[p].Type, lane) = m.reach;
                });
                /* Directional float rounding commutes with extrema. Reduce each 32-lane sub-tile
                 * in team scratch and publish one set of atomics per tile. */
                team.team_barrier();
                for(int stride = SRM_DEVICE_TILE / 2; stride > 0; stride /= 2) {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, tiles_per_team * stride), [&](int idx) {
                        const int h = idx / stride;
                        const int lane = idx - h * stride;
                        for(int d = 0; d < 3; ++d) {tile(h, d, lane) = fminf(tile(h, d, lane), tile(h, d, lane + stride));}
                        for(int k = 3; k < 12; ++k) {tile(h, k, lane) = fmaxf(tile(h, k, lane), tile(h, k, lane + stride));}
                    });
                    team.team_barrier();
                }
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, tiles_per_team), [&](int h) {
                    const int lo = tile_lo(h);
                    if(lo < 0 || tile(h, 0, 0) > tile(h, 3, 0)) {return;}
                    auto &e = d_bounds[lo];
                    for(int d = 0; d < 3; ++d) {
                        Kokkos::atomic_min(&e.lo[d], tile(h, d, 0));
                        Kokkos::atomic_max(&e.hi[d], tile(h, d + 3, 0));
                    }
                    for(int k = 0; k < 6; ++k) {
                        if(tile(h, k + 6, 0) >= 0) {Kokkos::atomic_max(&e.reach[k], tile(h, k + 6, 0));}
                    }
                });
            });
        }
        if(n_wide > 0) {
            stage = SRM_DEC_WIDE;
            long long wide_hits = 0;
            const bool built = srm_build_wide_bounds(exec, walk, d_wide, d_offsets, starts, counts, sorted,
                                                     membership, d_mem, np, nl, d_error, complete,
                                                     wide_scratch, wide_bounds, aborted_ids, wide_hits);
            n_pairs += wide_hits;
            wide_scratch.release_all();
            if(!built || n_normal > INT_MAX - wide_bounds.size) {return decline();}
        }
        const int n_wide_bounds = wide_bounds.size;
        const int n_fresh = n_normal + n_wide_bounds;
        if(n_retained > INT_MAX - n_fresh) {return SRM_DEC_PAIRS_CAP;}
        const int n_bounds = n_fresh + n_retained;
        if(n_bounds == 0) {
            if(!gizmo_gpu_copy_from_device_staged(&error, d_error, sizeof(error)) || error) {return decline();}
            device_outgoing = nullptr;
            return complete.expired() ? SRM_DEC_DEADLINE : 0u;
        }
        const auto *d_wide_bounds = wide_bounds.bounds.data;
        auto *d_order = merge_order.data;
        if(n_normal > 0 && n_wide_bounds > 0) {
            if(!merge_order.reserve(n_fresh, "srm_merge_order")) {return decline();}
            d_order = merge_order.data;
            const auto *wide_keys = wide_bounds.keys.data;
            /* The streams have disjoint source leaves. Each row's merged
             * position is its own index plus the number of smaller keys
             * in the other stream. Preserve rank/source/destination order. */
            Kokkos::parallel_for("srm_merge_bounds", SrmRange(exec, 0, n_fresh), KOKKOS_LAMBDA(int i) {
                if(i < n_normal) {
                    d_order[i + srm_lower_bound(wide_keys, n_wide_bounds, d_pairs[i])] = i;
                } else {
                    const int j = i - n_normal;
                    d_order[j + srm_lower_bound(d_pairs, n_normal, wide_keys[j])] = i;
                }
            });
        }
        const auto fresh_at = KOKKOS_LAMBDA(int i) -> const SourceReachEntry & {
            const int j = d_order ? d_order[i] : i;
            return j < n_normal ? d_bounds[j] : d_wide_bounds[j - n_normal];
        };
        const auto *cached = retained.data;
        const auto cached_at = KOKKOS_LAMBDA(int i) -> const SourceReachEntry & {return cached[i];};
        int *combined = nullptr;
        if(n_fresh && n_retained) {
            if(!combined_order.reserve(n_bounds, "srm_contribution_merge")) {return decline();}
            combined = combined_order.data;
            Kokkos::parallel_for("srm_merge_contributions", SrmRange(exec, 0, n_bounds), KOKKOS_LAMBDA(int i) {
                if(i < n_fresh) {
                    const auto &e = fresh_at(i);
                    const int before = srm_contribution_lower_bound(n_retained, walk.key(e.t_leaf, e.u_leaf), walk, cached_at);
                    combined[i + before] = i;
                } else {
                    const int j = i - n_fresh;
                    const auto &e = cached_at(j);
                    const int before = srm_contribution_lower_bound(n_fresh, walk.key(e.t_leaf, e.u_leaf), walk, fresh_at);
                    combined[j + before] = i;
                }
            });
        }
        const auto bound_at = KOKKOS_LAMBDA(int i) -> const SourceReachEntry & {
            const int j = combined ? combined[i] : i;
            return j < n_fresh ? fresh_at(j) : cached_at(j - n_fresh);
        };
        /* Exact post-filter surviving destination counts per source leaf: abort ONLY
         * leaves whose true surviving hit count exceeds SRM_BUILD_MAX_DESTS_PER_LEAF,
         * matching host build_own_lists() with zero false node-bound fallbacks. */
        Kokkos::deep_copy(exec, SrmBuildView<int>(d_counts, nl), 0);
        Kokkos::parallel_for("srm_leaf_hits", SrmRange(exec, 0, n_bounds), KOKKOS_LAMBDA(int i) {
            const auto &e = bound_at(i);
            if(e.lo[0] <= e.hi[0]) {Kokkos::atomic_inc(&d_counts[e.t_leaf]);}
        });
        /* Only fence before tile_offsets.reserve() if tile_offsets must actually grow/free. */
        if((size_t) n_bounds > tile_offsets.capacity) {
            if(!complete("srm_leaf_hits", n_bounds)) {return decline();}
            pin.disarm();
        }
        if(!tile_offsets.reserve(n_bounds, "srm_pack_offsets")) {return decline();}
        auto *d_pack_offsets = tile_offsets.data;
        int *d_out_meta = out_meta.data;
        Kokkos::deep_copy(exec, SrmBuildView<int>(d_out_meta, 2), 0);
        Kokkos::parallel_scan("srm_scan_outgoing", SrmRange(exec, 0, n_bounds),
                              KOKKOS_LAMBDA(int i, int &sum, bool final) {
            const auto &e = bound_at(i);
            const bool keep = e.lo[0] <= e.hi[0] && d_counts[e.t_leaf] <= SRM_BUILD_MAX_DESTS_PER_LEAF;
            if(final) {
                if(keep) {Kokkos::atomic_inc(&d_rank_counts[walk.leaves[e.u_leaf].owner]);}
                d_pack_offsets[i] = keep ? sum : -1;
                if(i == n_bounds - 1) {d_out_meta[0] = sum + (keep ? 1 : 0);}
            }
            sum += keep;
        });
        /* Compact aborted OWN leaves directly on device (O(n_own) ~ 4 KB vs 514 KB d_counts[nl] D2H). */
        int *d_aborted = aborted_dev.data;
        if(n_own > 0) {
            const int *d_own = own_leaves.data;
            Kokkos::parallel_for("srm_compact_aborted_leaves", SrmRange(exec, 0, n_own), KOKKOS_LAMBDA(int k) {
                const int leaf = d_own[k];
                if(d_counts[leaf] > SRM_BUILD_MAX_DESTS_PER_LEAF) {
                    const int slot = Kokkos::atomic_fetch_add(&d_out_meta[1], 1);
                    if(slot < n_own) {d_aborted[slot] = leaf;}
                }
            });
        }
        pin.reserve_total((3ULL + (size_t) nranks + (size_t) n_own) * sizeof(int) + 128ULL);
        int *h_out_err_pin = pin.download_async(d_error, 1);
        int *h_out_meta_pin = pin.download_async(d_out_meta, 2);
        int *h_rc_pin = (nranks > 0) ? pin.download_async(d_rank_counts, (size_t) nranks) : nullptr;
        int *h_ab_pin = (n_own > 0) ? pin.download_async(d_aborted, (size_t) n_own) : nullptr;
        if(!complete("srm_scan_outgoing", n_bounds)) {return decline();}
        int n_entries = 0, n_aborted_own = 0;
        if(h_out_err_pin) {
            error = h_out_err_pin[0];
        } else if(!gizmo_gpu_copy_from_device_staged(&error, d_error, sizeof(error))) {
            pin.disarm();
            return decline();
        }
        if(error) {pin.disarm(); return decline();}
        if(h_out_meta_pin) {
            n_entries = h_out_meta_pin[0];
            n_aborted_own = h_out_meta_pin[1];
        } else {
            int h_meta[2] = {0, 0};
            if(!gizmo_gpu_copy_from_device_staged(h_meta, d_out_meta, sizeof(h_meta))) {
                pin.disarm();
                return decline();
            }
            n_entries = h_meta[0];
            n_aborted_own = h_meta[1];
        }
        timing.finish(timing.route_index, part_start);
        stage = SRM_DEC_OUTPUT;
        if(n_aborted_own < 0 || n_aborted_own > n_own) {pin.disarm(); return decline();}
        if(nranks > 0) {
            if(h_rc_pin) {
                memcpy(send_counts.data(), h_rc_pin, (size_t) nranks * sizeof(int));
            } else if(!gizmo_gpu_copy_from_device_staged(send_counts.data(), d_rank_counts, (size_t) nranks * sizeof(int))) {
                pin.disarm();
                return decline();
            }
        }
        if(n_aborted_own > 0) {
            const size_t prev_ab = aborted_ids.size();
            if(h_ab_pin) {
                aborted_ids.insert(aborted_ids.end(), h_ab_pin, h_ab_pin + n_aborted_own);
            } else {
                std::vector<int> ab_host((size_t) n_aborted_own);
                if(!gizmo_gpu_copy_from_device_staged(ab_host.data(), d_aborted, (size_t) n_aborted_own * sizeof(int))) {
                    pin.disarm();
                    return decline();
                }
                aborted_ids.insert(aborted_ids.end(), ab_host.begin(), ab_host.end());
            }
            std::sort(aborted_ids.begin() + (ptrdiff_t) prev_ab, aborted_ids.end());
        }
        pin.disarm();
        timing.finish(timing.d2h_counts, part_start);
        if(n_entries > SRM_MAX_ENTRIES_PER_RANK || n_entries > INT_MAX / (int) sizeof(SourceReachEntry) ||
           !g_srm_device_outgoing.reserve(n_entries, "srm_outgoing")) {return decline();}
        auto *out = g_srm_device_outgoing.data;
        Kokkos::parallel_for("srm_pack_outgoing", SrmRange(exec, 0, n_bounds), KOKKOS_LAMBDA(int i) {
            const long long off = d_pack_offsets[i];
            if(off >= 0) {out[off] = bound_at(i);}
        });

        // Do not snapshot into the MPI-direct allocation. The previous cache
        // has already been filtered into retained scratch before this reserve.
        const bool save = may_seed && capture && n_entries > 0 && cache.fits(np, ntop, n_entries)
            && cache.entries.reserve(n_entries, "srm_contribution_entries");
        if(save) {
            Kokkos::deep_copy(exec, SrmBuildView<TopTreeWalkNode>(cache.top.data, ntop),
                SrmBuildView<const TopTreeWalkNode>(walk.top, ntop));
            Kokkos::deep_copy(exec, SrmBuildView<SourceReachEntry>(cache.entries.data, n_entries),
                SrmBuildView<const SourceReachEntry>(out, n_entries));
        }
        if(!complete("srm_pack_outgoing", n_entries)) {return decline();}
        timing.finish(timing.route_index, part_start);
        int byte_offset = 0;
        for(int r = 0; r < nranks; ++r) {
            send_offsets[r] = byte_offset;
            send_counts[r] *= (int) sizeof(SourceReachEntry);
            byte_offset += send_counts[r];
        }
        if(complete.expired()) {return SRM_DEC_DEADLINE;}
        if(save) {
            for(auto &leaf : leaf_host) {leaf.excluded = 0;}
            for(const int leaf : aborted_ids) {leaf_host[leaf].excluded = 1;}
            cache.leaves = std::move(leaf_host);
            cache.tick = tick;
            cache.layout = layout;
            cache.resident_top = resident_top != nullptr;
            cache.n_members = np;
            cache.n_top = ntop;
            cache.n_entries = n_entries;
            cache.packed = true;
            timing.seed_saved = true;
        }
        device_outgoing = out;
        return 0;
    } catch(...) {
        try {exec.fence("srm device build recovery");} catch(...) {
            gizmo_fatal_fast_exit(90009201, "SRM envelope build recovery fence failed");
        }
        (void) gizmo_gpu_check_last_error("srm device build recovery", np, -1, false);
        return decline();
    }
}

/* Build this rank's lists for its own leaves T.  Returns 0 on success; 1 if a member's reach cannot be bounded, an
 * allocation failed or a build guard tripped; 2 if a member is not at the current time (a moment refresh mid-step: the
 * next tree build can succeed).  A leaf whose lists would go to more than SRM_BUILD_MAX_DESTS_PER_LEAF leaves is flagged
 * in `aborted` and lists nothing (the node bound applies to it on every rank).  The deadline (only while the no-map
 * baseline is a volume-stopped probe) and rank entry budget abort early before unbounded work accumulates. */
int build_own_lists(std::vector<std::vector<SourceReachEntry>> &per_thread, const ModeBHostTreeView *hv,
                    std::vector<unsigned char> &aborted, double t_start, double &stage_done)
{
    const int tree_slots = All.TreeParticleSlots, base = All.TreeNodeIndexBase, local_end = base + MaxNodes;
    const int use_hv = (hv && hv->nodes && hv->nextnode && hv->father &&
                        hv->tree_base == base && hv->tree_slots >= tree_slots) ? 1 : 0;
    const int hv_nnodes = use_hv ? hv->num_nodes : 0;
    const ModeBHostNode *hv_nodes = use_hv ? hv->nodes : nullptr;
    const int *hv_nextnode = use_hv ? hv->nextnode : nullptr;
    const int *hv_father = use_hv ? hv->father : nullptr;
    const int n_own = (int) g_own.size();
    /* Strict per-batch member budget (~1M SourceReachMember entries ~ 72 MB peak temp storage). */
    const size_t kMaxBatchMembers = 1u << 20;

    /* On discrete non-coherent GPUs with HBM-resident P[], gather {pos, radius, type, behind}
     * once on the GPU in 65536-particle chunks + D2H DMA so build_own_lists() never XNACK-faults
     * all of P[] back to host DRAM on every treebuild. */
    static std::vector<GpuSourceReachParticle> g_srm_staged_p;
    const GpuSourceReachParticle *srm_p = nullptr;
    int srm_n = 0;
    if(gpu_domain_device_storage_active() && NumPart >= 256) {
        try {
            if((int) g_srm_staged_p.size() < NumPart) {
                g_srm_staged_p.resize((size_t) NumPart);
            }
            if(gpu_source_reach_gather_particles(g_srm_staged_p.data(), NumPart, All.Ti_Current)) {
                srm_p = g_srm_staged_p.data();
                srm_n = NumPart;
            }
        } catch(const std::bad_alloc &) {
            srm_p = nullptr;
            srm_n = 0;
        }
    }

    stage_done = MPI_Wtime();
    int failed = 0, behind = 0, stop_all = 0;
    std::atomic<long long> n_entries(0);
    const double deadline = g_off_vol_censored ? t_start + DMAX(4.0 * g_tb_local, 5.0) : -1.0;
    std::vector<size_t> leaf_nm;
    try {
        leaf_nm.assign((size_t) n_own, 0);
    } catch(...) {
        return 1;
    }

    int invalid_link = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) reduction(|:invalid_link)
#endif
    for(int s = 0; s < n_own; s++) {
        const int t_node = DomainNodeIndex[g_own[s].leaf];
        const int t_off = t_node - base;
        const int t_in_hv = (use_hv && t_off >= 0 && t_off < hv_nnodes);
        const int stop = t_in_hv ? hv_nodes[t_off].sibling : Nodes[t_node].u.d.sibling;
        int p = t_in_hv ? hv_nodes[t_off].nextnode : Nodes[t_node].u.d.nextnode;
        size_t cnt = 0;
        while(p >= 0 && p != stop) {
            if(p < tree_slots) {
                if(p >= g_covered_npart) {invalid_link = 1; break;}
                const int father_p = use_hv ? hv_father[p] : Father[p];
                const bool alive = (srm_p && p < srm_n) ? (srm_p[p].type >= 0) : (P[p].Mass > 0);
                if(father_p >= 0 && alive) {cnt++;}
                p = use_hv ? hv_nextnode[p] : Nextnode[p];
            } else if(p >= base && p < local_end) {
                const int p_off = p - base;
                p = (use_hv && p_off >= 0 && p_off < hv_nnodes) ? hv_nodes[p_off].nextnode : Nodes[p].u.d.nextnode;
            } else {
                break;
            }
        }
        leaf_nm[(size_t) s] = cnt;
    }

    if(invalid_link) {return 1;}

    int s_cursor = 0;
    while(s_cursor < n_own && !failed && !behind && !__atomic_load_n(&stop_all, __ATOMIC_RELAXED)) {
        if(deadline > 0 && wall_seconds() > deadline) {failed = 1; __atomic_store_n(&stop_all, 1, __ATOMIC_RELAXED); break;}
        if(leaf_nm[(size_t) s_cursor] == 0) {s_cursor++; continue;}

        /* Oversized single leaf: stream in <= kMaxBatchMembers chunks and merge bounds per u_leaf
         * in double precision so each (t, u) pair is emitted at most once. */
        if(leaf_nm[(size_t) s_cursor] > kMaxBatchMembers) {
            const int s = s_cursor++;
            const int t = g_own[s].leaf, t_node = DomainNodeIndex[t];
            const double widen = (double) g_widen_allowed[t], growth = (double) g_growth_allowed[t];
            const int t_off = t_node - base;
            const int t_in_hv = (use_hv && t_off >= 0 && t_off < hv_nnodes);
            const double tc[3] = {
                t_in_hv ? hv_nodes[t_off].center[0] : (double) Nodes[t_node].center[0],
                t_in_hv ? hv_nodes[t_off].center[1] : (double) Nodes[t_node].center[1],
                t_in_hv ? hv_nodes[t_off].center[2] : (double) Nodes[t_node].center[2]
            };
            const double th = 0.5 * (t_in_hv ? hv_nodes[t_off].len : (double) Nodes[t_node].len), thw[3] = {th, th, th};
            const int stop = t_in_hv ? hv_nodes[t_off].sibling : Nodes[t_node].u.d.sibling;
            int p = t_in_hv ? hv_nodes[t_off].nextnode : Nodes[t_node].u.d.nextnode;

            std::vector<int> u_slot;
            std::vector<SourceReachDoubleAccum> merged;
            try {
                u_slot.assign((size_t) (NTopleaves > 0 ? NTopleaves : 1), -1);
            } catch(...) {
                failed = 1;
                break;
            }

            int nonfinite = 0, leaf_aborted = 0;
            while(p >= 0 && p != stop && !failed && !behind && !leaf_aborted) {
                if(deadline > 0 && wall_seconds() > deadline) {failed = 1; __atomic_store_n(&stop_all, 1, __ATOMIC_RELAXED); break;}
                SourceReachLeafBatch ld;
                ld.t_leaf = t;
                double blo[8][3], bhi[8][3];
                for(int o = 0; o < 8; o++) {
                    ld.max_test[o] = -1.0;
                    for(int k = 0; k < 3; k++) {blo[o][k] = INFINITY; bhi[o][k] = -INFINITY;}
                }
                double chunk_reach_max = 0;
                size_t chunk_nm = 0;
                try {
                    while(p >= 0 && p != stop && chunk_nm < kMaxBatchMembers) {
                        if(p < g_covered_npart) {
                            const int father_p = use_hv ? hv_father[p] : Father[p];
                            const bool use_staged = (srm_p && p < srm_n);
                            const bool alive = use_staged ? (srm_p[p].type >= 0) : (P[p].Mass > 0);
                            if(father_p >= 0 && alive) {
                                if(use_staged ? srm_p[p].behind : (P[p].Ti_current != All.Ti_Current)) {behind = 1;}
                                const double h = SOURCE_REACH_RADIUS_MARGIN * (use_staged ? srm_p[p].radius : force_hmax_per_type_particle_radius(p));
                                g_covered[p] = float_at_or_below(h);
                                const double g = grown_radius(h, growth);
                                const double test = g_scale_max * g + widen;
                                if(!(g >= 0) || !std::isfinite(test)) {failed = 1; nonfinite = 1;}
                                SourceReachMember mem;
                                mem.pos[0] = use_staged ? srm_p[p].pos[0] : (double) P[p].Pos[0];
                                mem.pos[1] = use_staged ? srm_p[p].pos[1] : (double) P[p].Pos[1];
                                mem.pos[2] = use_staged ? srm_p[p].pos[2] : (double) P[p].Pos[2];
                                mem.off[0] = mem.pos[0] - tc[0];
                                mem.off[1] = mem.pos[1] - tc[1];
                                mem.off[2] = mem.pos[2] - tc[2];
                                nearest_image(mem.off[0], mem.off[1], mem.off[2]);
                                mem.reach = h;
                                mem.test  = test;
                                mem.type  = use_staged ? srm_p[p].type : (int) P[p].Type;
                                const int o = (mem.off[0] >= 0.0 ? 1 : 0) |
                                              (mem.off[1] >= 0.0 ? 2 : 0) |
                                              (mem.off[2] >= 0.0 ? 4 : 0);
                                for(int k = 0; k < 3; k++) {
                                    blo[o][k] = DMIN(blo[o][k], mem.off[k]);
                                    bhi[o][k] = DMAX(bhi[o][k], mem.off[k]);
                                }
                                if(test > ld.max_test[o]) {ld.max_test[o] = test;}
                                if(test > chunk_reach_max) {chunk_reach_max = test;}
                                ld.oct[o].push_back(mem);
                                chunk_nm++;
                            }
                            p = use_hv ? hv_nextnode[p] : Nextnode[p];
                        } else if(p >= base && p < local_end) {
                            const int p_off = p - base;
                            p = (use_hv && p_off >= 0 && p_off < hv_nnodes) ? hv_nodes[p_off].nextnode : Nodes[p].u.d.nextnode;
                        } else {
                            p = -1;
                            break;
                        }
                    }
                } catch(...) {
                    failed = 1;
                    break;
                }
                if(failed || behind || nonfinite || chunk_nm == 0) {break;}

                std::vector<SourceReachWorkItem> chunk_work;
                int over_time = 0;
                long long walk_visits = 0;
                try {
                    for(int o = 0; o < 8; o++) {
                        if(ld.oct[o].empty()) {continue;}
                        for(int k = 0; k < 3; k++) {
                            ld.bc[o][k]  = tc[k] + 0.5 * (blo[o][k] + bhi[o][k]);
                            ld.bhw[o][k] = 0.5 * (bhi[o][k] - blo[o][k]);
                        }
                        std::sort(ld.oct[o].begin(), ld.oct[o].end(),
                                  [](const SourceReachMember &a, const SourceReachMember &b) {return a.test > b.test;});
                    }
                    for_remote_leaves_near(tc, thw, chunk_reach_max, [&](int u, const double uc[3], double uh) -> int {
                        if(deadline > 0 && (++walk_visits & 255) == 0 && wall_seconds() > deadline) {over_time = 1; return 0;}
                        if((long long) chunk_work.size() == SRM_BUILD_MAX_DESTS_PER_LEAF &&
                           widest_member_exceeds_dest_budget(ld, deadline, stop_all, over_time)) {
                            leaf_aborted = 1; return 0;
                        }
                        if(over_time) {return 0;}
                        if((long long) chunk_work.size() >= SRM_MAX_BATCH_WORK) {over_time = 1; return 0;}
                        SourceReachWorkItem wi;
                        wi.batch_leaf = 0;
                        wi.u_leaf     = u;
                        wi.uc[0] = uc[0]; wi.uc[1] = uc[1]; wi.uc[2] = uc[2];
                        wi.uh = uh;
                        chunk_work.push_back(wi);
                        return 1;
                    });
                } catch(...) {
                    failed = 1;
                    break;
                }
                if(over_time) {failed = 1; __atomic_store_n(&stop_all, 1, __ATOMIC_RELAXED); break;}
                if(leaf_aborted) {break;}
                const long long n_work = (long long) chunk_work.size();
                if(n_work == 0) {continue;}

                std::vector<std::vector<SourceReachDoubleAccum>> chunk_thr;
                try {
                    chunk_thr.resize(per_thread.size());
                } catch(...) {
                    failed = 1;
                    break;
                }
                std::atomic<long long> chunk_hits(0);
                int chunk_leaf_aborted = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:failed)
#endif
                {
                SrmAtomicBudgetPool hit_pool(chunk_hits, SRM_BUILD_MAX_DESTS_PER_LEAF);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
                for(long long wi_idx = 0; wi_idx < n_work; wi_idx++) {
                    if(__atomic_load_n(&stop_all, __ATOMIC_RELAXED) ||
                       __atomic_load_n(&chunk_leaf_aborted, __ATOMIC_RELAXED)) {continue;}
                    if(deadline > 0 && (wi_idx & 255) == 0 && wall_seconds() > deadline) {
                        failed = 1; __atomic_store_n(&stop_all, 1, __ATOMIC_RELAXED); continue;
                    }
                    try {
#ifdef _OPENMP
                        std::vector<SourceReachDoubleAccum> &cout = chunk_thr[omp_get_thread_num()];
#else
                        std::vector<SourceReachDoubleAccum> &cout = chunk_thr[0];
#endif
                        const SourceReachWorkItem &wi = chunk_work[(size_t) wi_idx];
                        SourceReachDoubleAccum acc;
                        acc.u_leaf = wi.u_leaf;
                        if(eval_leaf_octants_against_remote(ld, wi, acc.lo, acc.hi, acc.rr)) {
                            /* Each wi_idx in chunk_work has a unique u_leaf, so exceeding the leaf limit
                             * within one chunk guarantees merged.size() > SRM_BUILD_MAX_DESTS_PER_LEAF. */
                            if(!hit_pool.take_one()) {
                                __atomic_store_n(&chunk_leaf_aborted, 1, __ATOMIC_RELAXED);
                                continue;
                            }
                            cout.push_back(acc);
                        }
                    } catch(...) {failed = 1;}
                }
                }
                if(failed) {break;}
                if(chunk_leaf_aborted) {leaf_aborted = 1; break;}
                try {
                    for(const auto &ct : chunk_thr) {
                        for(const auto &acc : ct) {
                            int slot = u_slot[(size_t) acc.u_leaf];
                            if(slot < 0) {
                                if((long long) merged.size() >= SRM_BUILD_MAX_DESTS_PER_LEAF) {
                                    leaf_aborted = 1;
                                    break;
                                }
                                slot = (int) merged.size();
                                u_slot[(size_t) acc.u_leaf] = slot;
                                merged.push_back(acc);
                            } else {
                                SourceReachDoubleAccum &dst = merged[(size_t) slot];
                                for(int k = 0; k < 3; k++) {
                                    dst.lo[k] = DMIN(dst.lo[k], acc.lo[k]);
                                    dst.hi[k] = DMAX(dst.hi[k], acc.hi[k]);
                                }
                                for(int k = 0; k < 6; k++) {
                                    if(acc.rr[k] > dst.rr[k]) {dst.rr[k] = acc.rr[k];}
                                }
                            }
                        }
                        if(leaf_aborted) {break;}
                    }
                } catch(...) {
                    failed = 1;
                    break;
                }
            }
            if(!failed && !behind && !nonfinite) {
                if(leaf_aborted) {
                    aborted[(size_t) s] = 1;
                } else {
                    const long long add_n = (long long) merged.size();
                    if(n_entries.fetch_add(add_n, std::memory_order_relaxed) + add_n > SRM_MAX_ENTRIES_PER_RANK) {
                        failed = 1; __atomic_store_n(&stop_all, 1, __ATOMIC_RELAXED);
                    } else {
                        try {
                            for(auto &acc : merged) {
                                per_thread[0].push_back(finalize_source_reach_entry(t, acc.u_leaf, acc.lo, acc.hi, acc.rr));
                            }
                        } catch(...) {
                            failed = 1;
                        }
                    }
                }
            }
            continue;
        }

        /* Normal batch: pack exact own leaves whose cumulative member count <= kMaxBatchMembers. */
        const int s_start = s_cursor;
        size_t batch_members = 0;
        while(s_cursor < n_own && (s_cursor - s_start) < 256) {
            const size_t nm_s = leaf_nm[(size_t) s_cursor];
            if(nm_s > kMaxBatchMembers) {break;}
            if(batch_members > 0 && batch_members + nm_s > kMaxBatchMembers) {break;}
            batch_members += nm_s;
            s_cursor++;
        }
        const int nb = s_cursor - s_start;
        std::vector<SourceReachLeafBatch> batch_leaves;
        std::vector<std::vector<SourceReachWorkItem>> leaf_work;
        try {
            batch_leaves.resize((size_t) nb);
            leaf_work.resize((size_t) nb);
        } catch(...) {
            failed = 1;
            break;
        }

        /* Gather members into 8 octants per leaf and collect candidate remote leaves. */
        std::atomic<long long> batch_candidates(0);
#ifdef _OPENMP
#pragma omp parallel reduction(|:failed, behind)
#endif
        {
        SrmAtomicBudgetPool cand_pool(batch_candidates, SRM_MAX_BATCH_WORK);
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
        for(int b = 0; b < nb; b++) {
            if(__atomic_load_n(&stop_all, __ATOMIC_RELAXED)) {continue;}
            if(deadline > 0 && wall_seconds() > deadline) {failed = 1; __atomic_store_n(&stop_all, 1, __ATOMIC_RELAXED); continue;}
            try {
                const int s = s_start + b;
                if(leaf_nm[(size_t) s] == 0) {continue;}
                OwnLeaf &own = g_own[s];
                SourceReachLeafBatch &ld = batch_leaves[(size_t) b];
                const int t = own.leaf, t_node = DomainNodeIndex[t];
                ld.t_leaf = t;
                const double widen = (double) g_widen_allowed[t], growth = (double) g_growth_allowed[t];
                const int t_off = t_node - base;
                const int t_in_hv = (use_hv && t_off >= 0 && t_off < hv_nnodes);
                const double tc[3] = {
                    t_in_hv ? hv_nodes[t_off].center[0] : (double) Nodes[t_node].center[0],
                    t_in_hv ? hv_nodes[t_off].center[1] : (double) Nodes[t_node].center[1],
                    t_in_hv ? hv_nodes[t_off].center[2] : (double) Nodes[t_node].center[2]
                };
                const double th = 0.5 * (t_in_hv ? hv_nodes[t_off].len : (double) Nodes[t_node].len), thw[3] = {th, th, th};
                double blo[8][3], bhi[8][3];
                for(int o = 0; o < 8; o++) {
                    ld.max_test[o] = -1.0;
                    for(int k = 0; k < 3; k++) {blo[o][k] = INFINITY; bhi[o][k] = -INFINITY;}
                }
                double t_reach_max = 0;
                int nm = 0, nonfinite = 0;
                const int stop = t_in_hv ? hv_nodes[t_off].sibling : Nodes[t_node].u.d.sibling;
                int p = t_in_hv ? hv_nodes[t_off].nextnode : Nodes[t_node].u.d.nextnode;
                while(p >= 0 && p != stop) {
                    if(p < g_covered_npart) {
                        const int father_p = use_hv ? hv_father[p] : Father[p];
                        const bool use_staged = (srm_p && p < srm_n);
                        const bool alive = use_staged ? (srm_p[p].type >= 0) : (P[p].Mass > 0);
                        if(father_p >= 0 && alive) {
                            if(use_staged ? srm_p[p].behind : (P[p].Ti_current != All.Ti_Current)) {behind = 1;}
                            const double h = SOURCE_REACH_RADIUS_MARGIN * (use_staged ? srm_p[p].radius : force_hmax_per_type_particle_radius(p));
                            g_covered[p] = float_at_or_below(h);
                            const double g = grown_radius(h, growth);
                            const double test = g_scale_max * g + widen;
                            if(!(g >= 0) || !std::isfinite(test)) {failed = 1; nonfinite = 1;}
                            SourceReachMember mem;
                            mem.pos[0] = use_staged ? srm_p[p].pos[0] : (double) P[p].Pos[0];
                            mem.pos[1] = use_staged ? srm_p[p].pos[1] : (double) P[p].Pos[1];
                            mem.pos[2] = use_staged ? srm_p[p].pos[2] : (double) P[p].Pos[2];
                            mem.off[0] = mem.pos[0] - tc[0];
                            mem.off[1] = mem.pos[1] - tc[1];
                            mem.off[2] = mem.pos[2] - tc[2];
                            nearest_image(mem.off[0], mem.off[1], mem.off[2]);
                            mem.reach = h;
                            mem.test  = test;
                            mem.type  = use_staged ? srm_p[p].type : (int) P[p].Type;
                            const int o = (mem.off[0] >= 0.0 ? 1 : 0) |
                                          (mem.off[1] >= 0.0 ? 2 : 0) |
                                          (mem.off[2] >= 0.0 ? 4 : 0);
                            for(int k = 0; k < 3; k++) {
                                blo[o][k] = DMIN(blo[o][k], mem.off[k]);
                                bhi[o][k] = DMAX(bhi[o][k], mem.off[k]);
                            }
                            if(test > ld.max_test[o]) {ld.max_test[o] = test;}
                            if(test > t_reach_max) {t_reach_max = test;}
                            ld.oct[o].push_back(mem);
                            nm++;
                        }
                        p = use_hv ? hv_nextnode[p] : Nextnode[p];
                    } else if(p >= base && p < local_end) {
                        const int p_off = p - base;
                        p = (use_hv && p_off >= 0 && p_off < hv_nnodes) ? hv_nodes[p_off].nextnode : Nodes[p].u.d.nextnode;
                    } else {
                        break;
                    }
                }
                if(nm == 0 || nonfinite) {
                    for(int o = 0; o < 8; o++) {std::vector<SourceReachMember>().swap(ld.oct[o]);}
                    continue;
                }
                for(int o = 0; o < 8; o++) {
                    if(ld.oct[o].empty()) {continue;}
                    for(int k = 0; k < 3; k++) {
                        ld.bc[o][k]  = tc[k] + 0.5 * (blo[o][k] + bhi[o][k]);
                        ld.bhw[o][k] = 0.5 * (bhi[o][k] - blo[o][k]);
                    }
                    std::sort(ld.oct[o].begin(), ld.oct[o].end(),
                              [](const SourceReachMember &a, const SourceReachMember &b) {return a.test > b.test;});
                }
                std::vector<SourceReachWorkItem> &lw = leaf_work[(size_t) b];
                long long walk_visits = 0;
                int over_time = 0;
                for_remote_leaves_near(tc, thw, t_reach_max, [&](int u, const double uc[3], double uh) -> int {
                    if(deadline > 0 && (++walk_visits & 255) == 0 && wall_seconds() > deadline) {
                        failed = 1; __atomic_store_n(&stop_all, 1, __ATOMIC_RELAXED); return 0;
                    }
                    if((long long) lw.size() == SRM_BUILD_MAX_DESTS_PER_LEAF &&
                       widest_member_exceeds_dest_budget(ld, deadline, stop_all, over_time)) {
                        aborted[(size_t) s] = 1; return 0;
                    }
                    if(over_time || !cand_pool.take_one()) {
                        failed = 1; __atomic_store_n(&stop_all, 1, __ATOMIC_RELAXED); return 0;
                    }
                    SourceReachWorkItem wi;
                    wi.batch_leaf = b;
                    wi.u_leaf     = u;
                    wi.uc[0] = uc[0]; wi.uc[1] = uc[1]; wi.uc[2] = uc[2];
                    wi.uh = uh;
                    lw.push_back(wi);
                    return 1;
                });
                if(aborted[(size_t) s]) {
                    const long long discarded = (long long) lw.size();
                    std::vector<SourceReachWorkItem>().swap(lw);
                    batch_candidates.fetch_sub(discarded, std::memory_order_relaxed);
                    for(auto &oct : ld.oct) {std::vector<SourceReachMember>().swap(oct);}
                }
            } catch(...) {failed = 1;}
        }
        }

        if(failed || behind || __atomic_load_n(&stop_all, __ATOMIC_RELAXED)) {break;}

        /* Flatten and evaluate candidate (leaf, remote_leaf) pairs in bounded chunks so flattening
         * does not duplicate the entire batch's candidate staging in memory. */
        std::vector<size_t> batch_first(per_thread.size(), 0);
        std::vector<SrmLeafDestState> leaf_state;
        try {
            for(size_t tid = 0; tid < per_thread.size(); tid++) {batch_first[tid] = per_thread[tid].size();}
            leaf_state.assign((size_t) nb, SrmLeafDestState{0, 0});
        } catch(...) {
            failed = 1;
            break;
        }
        int any_leaf_aborted = 0;
        int b_cur = 0;
        while(b_cur < nb && !failed && !__atomic_load_n(&stop_all, __ATOMIC_RELAXED)) {
            std::vector<SourceReachWorkItem> batch_work;
            try {
                size_t chunk_sz = 0;
                int b_end = b_cur;
                while(b_end < nb) {
                    const size_t lw_sz = leaf_work[(size_t) b_end].size();
                    if(chunk_sz > 0 && chunk_sz + lw_sz > SRM_WORK_CHUNK) {break;}
                    chunk_sz += lw_sz;
                    b_end++;
                }
                batch_work.reserve(chunk_sz);
                for(int b = b_cur; b < b_end; b++) {
                    batch_work.insert(batch_work.end(), leaf_work[(size_t) b].begin(), leaf_work[(size_t) b].end());
                    std::vector<SourceReachWorkItem>().swap(leaf_work[(size_t) b]);
                }
                b_cur = b_end;
            } catch(...) {
                failed = 1;
                break;
            }

            /* Evaluate this chunk's (t, u) pairs across threads with O(1) 8-octant culling. */
            const long long n_work = (long long) batch_work.size();
            if(n_work == 0) {continue;}
#ifdef _OPENMP
#pragma omp parallel reduction(|:failed)
#endif
            {
            SrmAtomicBudgetPool entry_pool(n_entries, SRM_MAX_ENTRIES_PER_RANK);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
            for(long long wi_idx = 0; wi_idx < n_work; wi_idx++) {
                if(__atomic_load_n(&stop_all, __ATOMIC_RELAXED)) {continue;}
                if(deadline > 0 && (wi_idx & 255) == 0 && wall_seconds() > deadline) {
                    failed = 1; __atomic_store_n(&stop_all, 1, __ATOMIC_RELAXED); continue;
                }
                try {
#ifdef _OPENMP
                    std::vector<SourceReachEntry> &out = per_thread[omp_get_thread_num()];
#else
                    std::vector<SourceReachEntry> &out = per_thread[0];
#endif
                    const SourceReachWorkItem &wi = batch_work[(size_t) wi_idx];
                    SrmLeafDestState &ls = leaf_state[(size_t) wi.batch_leaf];
                    if(__atomic_load_n(&ls.aborted, __ATOMIC_RELAXED)) {continue;}
                    const SourceReachLeafBatch &ld = batch_leaves[(size_t) wi.batch_leaf];
                    double lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
                    double rr[6] = {-1, -1, -1, -1, -1, -1};
                    if(!eval_leaf_octants_against_remote(ld, wi, lo, hi, rr)) {continue;}
                    const long long nd = __atomic_add_fetch(&ls.dests, 1LL, __ATOMIC_RELAXED);
                    if(nd > SRM_BUILD_MAX_DESTS_PER_LEAF) {
                        __atomic_store_n(&ls.aborted, 1, __ATOMIC_RELAXED);
                        __atomic_store_n(&any_leaf_aborted, 1, __ATOMIC_RELAXED);
                        continue;
                    }
                    if(!entry_pool.take_one()) {
                        failed = 1; __atomic_store_n(&stop_all, 1, __ATOMIC_RELAXED);
                        continue;
                    }
                    out.push_back(finalize_source_reach_entry(ld.t_leaf, wi.u_leaf, lo, hi, rr));
                } catch(...) {failed = 1;}
            }
            }
        }
        std::vector<std::vector<SourceReachWorkItem>>().swap(leaf_work);
        if(!failed && !behind && any_leaf_aborted) {
            for(int b = 0; b < nb; b++) {
                if(leaf_state[(size_t) b].aborted) {aborted[(size_t) (s_start + b)] = 1;}
            }
            long long removed = 0;
            for(size_t tid = 0; tid < per_thread.size(); tid++) {
                auto &vec = per_thread[tid];
                size_t w = batch_first[tid];
                for(size_t r = w; r < vec.size(); r++) {
                    const int slot = own_slot(vec[r].t_leaf);
                    if(slot >= 0 && aborted[(size_t) slot]) {removed++; continue;}
                    if(w != r) {vec[w] = vec[r];}
                    w++;
                }
                vec.resize(w);
            }
            if(removed > 0) {n_entries.fetch_sub(removed, std::memory_order_relaxed);}
        }
    }
    return failed ? 1 : (behind ? 2 : 0);
}

inline bool by_u_then_t(const SourceReachEntry &a, const SourceReachEntry &b) {return a.u_leaf < b.u_leaf || (a.u_leaf == b.u_leaf && a.t_leaf < b.t_leaf);}

template<class T>
using SrmDeviceView = Kokkos::View<T *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

template<class T>
using SrmHostView = Kokkos::View<T *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

struct SrmTopWorkspace {
    SrmBuildBuffer<TopTreeWalkNode> walk_buf;
    SrmBuildBuffer<int> leaf_index_buf;
    SrmBuildBuffer<float> widen_buf;
    SrmBuildBuffer<float> growth_buf;
    TopTreeWalkNode *walk = nullptr;
    int *leaf_index = nullptr;
    float *widen = nullptr;
    float *growth = nullptr;

    size_t total_bytes() const
    {
        return walk_buf.bytes() + leaf_index_buf.bytes() + widen_buf.bytes() + growth_buf.bytes();
    }

    void release_unfenced()
    {
        walk_buf.release_unfenced();
        leaf_index_buf.release_unfenced();
        widen_buf.release_unfenced();
        growth_buf.release_unfenced();
        walk = nullptr; leaf_index = nullptr; widen = growth = nullptr;
    }

    void release()
    {
        if(walk_buf.data || leaf_index_buf.data || widen_buf.data || growth_buf.data) {
            if(Kokkos::is_initialized() && !Kokkos::is_finalized()) {
                try {Kokkos::fence("srm_top_workspace_release");}
                catch(...) {gizmo_fatal_fast_exit(90009201, "SRM top workspace release fence failed");}
            }
            release_unfenced();
        }
    }
    ~SrmTopWorkspace() {release();}
};
static SrmTopWorkspace g_srm_top_workspace;

bool srm_build_top_device(SrmTopWorkspace &w)
{
    SrmScratchInUseGuard top_in_use_guard;
    ForcePublishedGpuTree tree{};
    const size_t need_walk = (size_t) NTopnodes * sizeof(TopTreeWalkNode);
    const size_t need_li   = (size_t) NTopleaves * sizeof(int);
    const size_t need_wg   = (size_t) NTopleaves * sizeof(float);
    const size_t extra_bytes = (need_walk > w.walk_buf.bytes() ? need_walk : 0)
                             + (need_li > w.leaf_index_buf.bytes() ? need_li : 0)
                             + (need_wg > w.widen_buf.bytes() ? need_wg : 0)
                             + (need_wg > w.growth_buf.bytes() ? need_wg : 0);
    if(!srm_device_build_available() || !force_tree_published_gpu_view(tree) ||
       !tree.nodes || tree.local_nodes < NTopnodes || (extra_bytes > 0 && !gizmo_gpu_let_hbm_fits(extra_bytes))) {return false;}
    using Exec = Kokkos::DefaultExecutionSpace;
    try {
        g_top_walk.resize(NTopnodes);
        if(!w.walk_buf.reserve((size_t) NTopnodes, "srm_top")
           || !w.leaf_index_buf.reserve((size_t) NTopleaves, "srm_top_leaf_index")
           || !w.widen_buf.reserve((size_t) NTopleaves, "srm_top_widen")
           || !w.growth_buf.reserve((size_t) NTopleaves, "srm_top_growth")) {return false;}
        w.walk = w.walk_buf.data;
        w.leaf_index = w.leaf_index_buf.data;
        w.widen = w.widen_buf.data;
        w.growth = w.growth_buf.data;
        if(!w.walk || !w.leaf_index || !w.widen || !w.growth) {return false;}
        const Exec exec;
        SrmPinnedCursor pin(exec);
        const int base = tree.node_base, ntop = NTopnodes, ntl = NTopleaves;
        const auto walk = w.walk;
        const auto leaf_index = w.leaf_index;
        const auto widen = w.widen, growth = w.growth;
        const auto center = tree.nodes->center;
        const auto len = tree.nodes->len;
        const auto next = tree.nodes->nextnode, sibling = tree.nodes->sibling, father = tree.nodes->father;
        const auto vmax = tree.nodes->vmax, divvmax = tree.nodes->divVmax;
        const double drift = g_lifetime_drift;
        const size_t pin_need = (size_t) ntl * sizeof(int)
                              + (size_t) ntop * sizeof(TopTreeWalkNode)
                              + 2ULL * (size_t) ntl * sizeof(float) + 256ULL;
        pin.reserve_total(pin_need);
        if(!pin.upload(leaf_index, DomainNodeIndex, (size_t) ntl)) {return false;}
        Kokkos::parallel_for("srm_top_seed", Kokkos::RangePolicy<Exec>(exec, 0, ntop), KOKKOS_LAMBDA(int k) {
            auto &row = walk[k];
            for(int d = 0; d < 3; ++d) {row.center[d] = center[k][d];}
            row.half_len = 0.5 * len[k];
            row.half_enclose = float_at_or_above(row.half_len);
            row.leaf = -1;
            row.next_rel = (next[k] >= base && next[k] < base + ntop) ? next[k] - base : -1;
            row.sib_rel = (sibling[k] >= base && sibling[k] < base + ntop) ? sibling[k] - base : -1;
        });
        /* Outward rounding is monotone, so the maximum of individually
         * propagated seeds equals a bottom-up enclosing-cube reduction. */
        Kokkos::parallel_for("srm_top_enclose", Kokkos::RangePolicy<Exec>(exec, 0, ntop), KOKKOS_LAMBDA(int k) {
            float h = float_at_or_above(walk[k].half_len);
            int child = k;
            for(int parent = father[child] - base; parent >= 0 && parent < child; parent = father[child] - base) {
                double d = 0.0;
                for(int axis = 0; axis < 3; ++axis) {
                    d = DMAX(d, fabs(center[child][axis] - center[parent][axis]));
                }
                h = float_at_or_above(d + (double) h);
                if(Kokkos::atomic_fetch_max(&walk[parent].half_enclose, h) >= h) {break;}
                child = parent;
            }
        });
        Kokkos::parallel_for("srm_top_allowances", Kokkos::RangePolicy<Exec>(exec, 0, ntl), KOKKOS_LAMBDA(int leaf) {
            const int k = leaf_index[leaf] - base;
            walk[k].leaf = leaf;
            widen[leaf] = float_at_or_below(DMIN(TREE_NODE_WIDENING_DELTA((double) vmax[k], drift),
                                               SOURCE_REACH_MAX_WIDEN_LEAF_MULT * len[k]));
            growth[leaf] = float_at_or_below(DMIN((double) divvmax[k] * drift, SOURCE_REACH_MAX_GROWTH_ALLOWANCE));
        });
        TopTreeWalkNode *h_walk_pin = pin.download_async(walk, (size_t) ntop);
        float *h_widen_pin = pin.download_async(widen, (size_t) ntl);
        float *h_growth_pin = pin.download_async(growth, (size_t) ntl);
        exec.fence("srm_top_build");
        if(h_walk_pin) { memcpy(g_top_walk.data(), h_walk_pin, (size_t) ntop * sizeof(TopTreeWalkNode)); }
        else { Kokkos::deep_copy(exec, SrmHostView<TopTreeWalkNode>(g_top_walk.data(), ntop), SrmDeviceView<const TopTreeWalkNode>(walk, ntop)); }
        if(h_widen_pin) { memcpy(g_widen_allowed.data(), h_widen_pin, (size_t) ntl * sizeof(float)); }
        else { Kokkos::deep_copy(exec, SrmHostView<float>(g_widen_allowed.data(), ntl), SrmDeviceView<const float>(widen, ntl)); }
        if(h_growth_pin) { memcpy(g_growth_allowed.data(), h_growth_pin, (size_t) ntl * sizeof(float)); }
        else { Kokkos::deep_copy(exec, SrmHostView<float>(g_growth_allowed.data(), ntl), SrmDeviceView<const float>(growth, ntl)); }
        if(!h_walk_pin || !h_widen_pin || !h_growth_pin) { exec.fence("srm_top_build_fallback"); }
        pin.disarm();
        return !gizmo_gpu_check_last_error("srm_top_build", ntop, -1, false);
    } catch(...) {
        try {Kokkos::fence("srm_top_recover");} catch(...) {
            gizmo_fatal_fast_exit(90009201, "SRM top metadata fence failed");
        }
        (void) gizmo_gpu_check_last_error("srm_top_recover", NTopnodes, -1, false);
        return false;
    }
}

struct SrmDeviceReceive {
    SourceReachEntry *entries = nullptr;
    int *offsets = nullptr;
    int count = 0;

    void release()
    {
        if(entries) {gizmo_gpu_free_device(entries);}
        if(offsets) {gizmo_gpu_free_device(offsets);}
        entries = nullptr;
        offsets = nullptr;
        count = 0;
    }

    ~SrmDeviceReceive() { release(); }
};

SrmDeviceReceive g_device_receive;
SrmBuildBuffer<SourceReachEntry, true> g_srm_device_incoming;
std::atomic<bool> g_recv_host_ready{true};
std::mutex g_recv_host_mutex;

/* Host callers can enter concurrently from a walk. A failed copy leaves the
 * device CSR intact and the caller must use the full node bound. */
bool srm_ensure_host_recv()
{
    if(g_recv_host_ready.load(std::memory_order_acquire)) {return true;}
    std::lock_guard<std::mutex> lock(g_recv_host_mutex);
    if(g_recv_host_ready.load(std::memory_order_relaxed)) {return true;}
    try {
        g_recv.resize((size_t) g_device_receive.count);
        if(!gizmo_gpu_copy_from_device_staged(g_recv.data(), g_device_receive.entries,
                                            g_recv.size() * sizeof(SourceReachEntry))) {return false;}
        g_recv_host_ready.store(true, std::memory_order_release);
        return true;
    } catch(const std::bad_alloc &) {return false;}
}

struct SrmRecvScratch {
    SrmBuildBuffer<uint64_t> key;
    SrmBuildBuffer<int> permutation;
    SrmBuildBuffer<int> own_leaves;
    size_t total_bytes() const {return key.bytes() + permutation.bytes() + own_leaves.bytes();}
    void release_all_unfenced()
    {
        key.release_unfenced();
        permutation.release_unfenced();
        own_leaves.release_unfenced();
    }
};
static SrmRecvScratch g_srm_recv_scratch;

struct SrmReceiveWorkspace {
    SrmScratchInUseGuard recv_in_use_guard;
    SourceReachEntry *wire = nullptr;
    uint64_t *key = nullptr;
    int *permutation = nullptr;
    int *own_leaves = nullptr;
    SrmDeviceReceive csr;
    std::vector<int> host_offsets;

    bool allocate(int n)
    {
        const size_t records = (size_t) std::max(n, 1);
        const size_t leaves = std::max(g_own.size(), (size_t) 1);
        const size_t sort_scratch = records * 2 * (sizeof(uint64_t) + sizeof(int));
        const size_t extra_key = (records > g_srm_recv_scratch.key.capacity) ? records * sizeof(uint64_t) : 0;
        const size_t extra_perm = (records > g_srm_recv_scratch.permutation.capacity) ? records * sizeof(int) : 0;
        const size_t extra_own = (leaves > g_srm_recv_scratch.own_leaves.capacity) ? leaves * sizeof(int) : 0;
        const size_t bytes = records * sizeof(SourceReachEntry) + extra_key + extra_perm
                           + (leaves + 1) * sizeof(int) + extra_own + sort_scratch;
        if(!g_srm_device_incoming.reserve(records, "srm_recv_wire", bytes)) {return false;}
        host_offsets.resize(g_own.size() + 1);
        wire = g_srm_device_incoming.data;
        if(!g_srm_recv_scratch.key.reserve(records, "srm_recv_keys")
           || !g_srm_recv_scratch.permutation.reserve(records, "srm_recv_order")
           || !g_srm_recv_scratch.own_leaves.reserve(leaves, "srm_recv_own_leaves")) {return false;}
        csr.entries = static_cast<SourceReachEntry *>(gizmo_gpu_alloc_device(records * sizeof(*wire), "srm_recv_entries"));
        csr.offsets = static_cast<int *>(gizmo_gpu_alloc_device((leaves + 1) * sizeof(int), "srm_recv_offsets"));
        key = g_srm_recv_scratch.key.data;
        permutation = g_srm_recv_scratch.permutation.data;
        own_leaves = g_srm_recv_scratch.own_leaves.data;
        csr.count = n;
        return wire && csr.entries && csr.offsets && key && permutation && own_leaves;
    }

    void release()
    {
        key = nullptr;
        permutation = nullptr;
        own_leaves = nullptr;
        const bool over_cap = g_srm_recv_scratch.total_bytes() > srm_scratch_retain_cap_bytes();
        if(over_cap || csr.entries || csr.offsets) {
            if(Kokkos::is_initialized() && !Kokkos::is_finalized()) {
                try {Kokkos::fence("srm_recv_workspace_release");}
                catch(...) {gizmo_fatal_fast_exit(90009201, "SRM recv workspace release fence failed");}
                if(csr.entries) {gizmo_gpu_free_device_unfenced(csr.entries);}
                if(csr.offsets) {gizmo_gpu_free_device_unfenced(csr.offsets);}
            }
            if(over_cap) {g_srm_recv_scratch.release_all_unfenced();}
            csr.entries = nullptr;
            csr.offsets = nullptr;
            csr.count = 0;
        }
    }

    ~SrmReceiveWorkspace() { release(); }
};

/* The message order is immaterial to the CSR. Unique (U,T) keys give the
 * same per-U ordering and binary searches as the host installation. */
bool srm_install_device_recv(SrmReceiveWorkspace &w)
{
    using Exec = Kokkos::DefaultExecutionSpace;
    std::vector<int> leaves;
    try {
        leaves.resize(g_own.size());
        for(size_t i = 0; i < leaves.size(); ++i) {leaves[i] = g_own[i].leaf;}
        const Exec exec;
        SrmPinnedCursor pin(exec);
        const int n = w.csr.count, nown = (int) leaves.size();
        const auto wire = w.wire, entries = w.csr.entries;
        const auto key = w.key;
        const auto order = w.permutation, offsets = w.csr.offsets, own = w.own_leaves;
        pin.reserve_total((2ULL * (size_t) nown + 1ULL) * sizeof(int) + 128ULL);
        if(nown && !pin.upload(own, leaves.data(), (size_t) nown)) {return false;}
        Kokkos::parallel_for("srm_recv_keys", Kokkos::RangePolicy<Exec>(exec, 0, n), KOKKOS_LAMBDA(int i) {
            key[i] = ((uint64_t) wire[i].u_leaf << 32) | (uint32_t) wire[i].t_leaf;
            order[i] = i;
        });
        if(n > 1) {
            Kokkos::Experimental::sort_by_key(exec, SrmDeviceView<uint64_t>(key, n), SrmDeviceView<int>(order, n));
        }
        Kokkos::parallel_for("srm_recv_install", Kokkos::RangePolicy<Exec>(exec, 0, n), KOKKOS_LAMBDA(int i) {
            entries[i] = wire[order[i]];
        });
        Kokkos::parallel_for("srm_recv_offsets", Kokkos::RangePolicy<Exec>(exec, 0, nown + 1), KOKKOS_LAMBDA(int slot) {
            if(slot == nown) {offsets[slot] = n; return;}
            const uint64_t target = (uint64_t) own[slot] << 32;
            int first = 0, end = n;
            while(first < end) {
                const int m = first + (end - first) / 2;
                if(key[m] < target) {first = m + 1;} else {end = m;}
            }
            offsets[slot] = first;
        });
        int *h_off_pin = pin.download_async(offsets, (size_t) nown + 1);
        exec.fence("srm_recv_install");
        if(h_off_pin) {
            memcpy(w.host_offsets.data(), h_off_pin, ((size_t) nown + 1) * sizeof(int));
        } else {
            Kokkos::deep_copy(exec, SrmHostView<int>(w.host_offsets.data(), nown + 1),
                              SrmDeviceView<const int>(offsets, nown + 1));
            exec.fence("srm_recv_install_fallback");
        }
        pin.disarm();
        return !gizmo_gpu_check_last_error("srm_recv_install", n, -1, false);
    } catch(...) {
        try {Kokkos::fence("srm_recv_install_recover");} catch(...) {
            gizmo_fatal_fast_exit(90009201, "SRM receiver installation fence failed");
        }
        (void) gizmo_gpu_check_last_error("srm_recv_install_recover", w.csr.count, -1, false);
        return false;
    }
}

/* GPU-aware MPI completes all writes to the registered receive buffer at
 * Waitall. Fence before handing that buffer to a Kokkos reader or a staged
 * copy. Where CUDA exposes a host RDMA flush, also make remote writes visible
 * to the owning context explicitly. Otherwise we use MPI's device-buffer
 * completion contract (including HIP Cray GTL). */
bool srm_device_receive_visible()
{
    try {
        Kokkos::fence("srm MPI receive complete");
    } catch(...) {
        try {Kokkos::fence("srm MPI receive recovery");} catch(...) {
            gizmo_fatal_fast_exit(90009201, "SRM receive visibility recovery fence failed");
        }
        (void) gizmo_gpu_check_last_error("srm MPI receive recovery", 0, -1, false);
        return false;
    }
#if defined(KOKKOS_ENABLE_CUDA) && CUDART_VERSION >= 11040
    int device = 0, options = 0;
    if(cudaGetDevice(&device) != cudaSuccess ||
       cudaDeviceGetAttribute(&options, cudaDevAttrGPUDirectRDMAFlushWritesOptions, device) != cudaSuccess ||
       ((options & cudaFlushGPUDirectRDMAWritesOptionHost) &&
        cudaDeviceFlushGPUDirectRDMAWrites(cudaFlushGPUDirectRDMAWritesTargetCurrentDevice,
                                          cudaFlushGPUDirectRDMAWritesToOwner) != cudaSuccess)) {
        (void) gizmo_gpu_check_last_error("srm MPI receive visibility", 0, -1, false);
        return false;
    }
#endif
    return true;
}

void srm_exchange_device(const SourceReachEntry *outgoing, SourceReachEntry *incoming,
                         const std::vector<int> &sc, const std::vector<int> &sd,
                         const std::vector<int> &rc, const std::vector<int> &rd)
{
    constexpr int window = 32;
    MPI_Request req[2 * window];
    const auto send = reinterpret_cast<const char *>(outgoing);
    auto recv = reinterpret_cast<char *>(incoming);
    for(int first = 1; first < NTask; first += window) {
        const int end = std::min(NTask, first + window);
        int used = 0;
        for(int shift = first; shift < end; ++shift) {
            const int peer = (ThisTask + NTask - shift) % NTask;
            if(rc[peer] && MPI_Irecv(recv + rd[peer], rc[peer], MPI_BYTE, peer,
                                    TAG_ALLTOALLV_P2P, MPI_COMM_WORLD, &req[used++]) != MPI_SUCCESS) {
                gizmo_fatal_fast_exit(90009201, "SRM device receive failed");
            }
        }
        for(int shift = first; shift < end; ++shift) {
            const int peer = (ThisTask + shift) % NTask;
            if(sc[peer] && MPI_Isend(send + sd[peer], sc[peer], MPI_BYTE, peer,
                                    TAG_ALLTOALLV_P2P, MPI_COMM_WORLD, &req[used++]) != MPI_SUCCESS) {
                gizmo_fatal_fast_exit(90009201, "SRM device send failed");
            }
        }
        if(used && MPI_Waitall(used, req, MPI_STATUSES_IGNORE) != MPI_SUCCESS) {
            gizmo_fatal_fast_exit(90009201, "SRM device exchange failed");
        }
    }
}

void release_all(void)
{
    g_valid = 0;
    g_build_hmax_gen = -1;
    __atomic_store_n(&g_stale_count, 0, __ATOMIC_RELAXED);
    std::vector<SourceReachEntry>().swap(g_recv);
    gx_sender_invalidate_srm_recv();
    g_device_receive.release();
    g_srm_preflight_cache.release();
    g_recv_host_ready.store(true, std::memory_order_relaxed);
    std::vector<OwnLeaf>().swap(g_own);
    std::vector<int>().swap(g_leaf_to_own_slot);
    if(g_covered) {gizmo_gpu_free_shared(g_covered); g_covered = nullptr;}
    g_covered_capacity = g_covered_npart = 0;
    std::vector<float>().swap(g_widen_allowed);
    std::vector<float>().swap(g_growth_allowed);
    std::vector<unsigned char>().swap(g_stale);
    std::vector<float>().swap(g_top_enclose);
    std::vector<TopTreeWalkNode>().swap(g_top_walk);
    g_map = nullptr;
}

/* A build that did not complete, from the vote all ranks agree on: 1 = not possible on this tree (a partial tree, members
 * behind the current time), retried at the next tree; 0 = it failed doing the work (allocation, a reach that cannot be
 * bounded, an exchange too large, or a configuration where it can never work): its time is charged as the map's cost and
 * the map is off until the corridor imbalance again exceeds both that cost and the imbalance it was wanted at. */
void build_failed(int vote, double t_call, unsigned dec_mask = 0)
{
    g_srm_contributions.release();
    if(dec_mask && ThisTask == 0) {
        printf("..srm_build_split build_failed dec_mask=0x%03x\n", dec_mask);
    }
    g_tree_ti = -1;   /* not repeated before the next tree */
    if(vote == 0 && g_wanted) {
        const double t_failed = MPI_Wtime() - t_call;
        g_b_local = g_map_this_tree ? g_b_local + t_failed : t_failed;   /* every attempt of this tree, as for a successful build */
        g_b_dirty = 1;
        g_wanted = 0; g_E_nogain = (!g_map_this_tree && g_n_tree > 0) ? DMAX(g_E_off_last, g_E_tree) : g_E_off_last;
        if(ThisTask == 0) {printf("source-reach map: off (its build failed)\n"); fflush(stdout);}
    }
    release_all();
}

/* A time in microseconds for the gate's 64-bit vote. */
inline long long vote_us(double t) {return (t > 0) ? (long long) (t * 1.0e6) : 0;}

/* Build the map now at All.Ti_Current (collective; caller already verified g_wanted). */
void build_now(int usable, bool try_contributions = false, bool allow_seed = false)
{
    /* Retain only addresses that may be registered in an MPI IPC cache. */
    struct UnexposedWireCleanup {
        ~UnexposedWireCleanup()
        {
            g_srm_device_incoming.release_unexposed();
            g_srm_device_outgoing.release_unexposed();
        }
    } wire_cleanup;
    g_valid = 0;
    g_now_ti = -1;
    gx_sender_invalidate_srm_recv();
    g_device_receive.release();
    g_recv_host_ready.store(true, std::memory_order_relaxed);
    const double t_call = MPI_Wtime();
    const double t_wall0 = wall_seconds();
    double t_lists_start = 0.0, t_device_attempt = 0.0, t_decline_vote = 0.0;
    SrmDeviceListTiming device_timing;
    double t_stage_done = 0.0, t_lists_done = 0.0, t_top_done = 0.0, t_cov_done = 0.0;
    /* each vote: 2 = go on, 1 = not possible on this tree, 0 = failed (build_failed); MPI_MIN takes the worst */
    int ok = (usable && NTopleaves > 0 && All.TreeNodeIndexBase > 0 && Nodes != NULL && Nextnode != NULL) ? 2 : 1;
    if(NTask <= 1) {ok = 0;}   /* no other rank to route to */
#if defined(BOX_SHEARING) && (BOX_SHEARING > 1)
    ok = 0;   /* the shear offset moves the radial wrap over the tree's lifetime, which no particle motion bound covers: node bound */
#endif
    /* Borrow the host tree only when a previous consumer has prepared it. */
    const ModeBHostTreeView *hv = ok == 2 ? mode_b_host_tree_view_if_ready() : nullptr;
    const double t_view_done = MPI_Wtime();
    double top_host_view = 0, lists_host_view = 0;
    const auto &cache = g_srm_contributions;
    const bool can_reuse = try_contributions && cache.valid && cache.tick == All.Ti_Current
        && cache.layout == particle_arena::layout_stamp().generation
        && cache.n_members == NumPart && cache.n_top == NTopnodes && cache.leaves.size() == (size_t)NTopleaves
        && cache.n_entries > 0;
    const int admission[2] = {ok, can_reuse};
    int all_admission[2] = {};
    MPI_Allreduce(admission, all_admission, 2, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    int ok_all = all_admission[0];
    if(ok_all < 2) {build_failed(ok_all, t_call); return;}

    tree_lifetime_ensure();   /* collective, rank-uniform here: run before any fallible local setup */
    const double t_vote_done = MPI_Wtime();
    g_build_ti = All.Ti_Current;
    g_lifetime_drift = tree_lifetime_drift();
    g_scale_max = gizmo_ghost_safety_factor() * gizmo_ghost_safety_factor();
    std::vector<int> send_counts, recv_counts, send_offsets, recv_offsets, ab_counts, ab_offsets, ab_all;
    std::vector<SourceReachEntry> outgoing;
    const SourceReachEntry *device_outgoing = nullptr;
    bool device_lists = false;
    SrmScratchInUseGuard build_in_use_guard;
    SrmTopWorkspace &device_top = g_srm_top_workspace;
    bool top_resident = false;
    double t_counts_done = 0.0, t_exchange_done = 0.0, t_install_done = 0.0;
    std::vector<int> aborted_ids;   /* own leaves whose lists would go to too many leaves */
    try {
        if(NumPart > g_covered_capacity) {
            auto *grown = static_cast<float *>(gizmo_gpu_alloc_shared((size_t) NumPart * sizeof(float), "source_reach_coverage"));
            if(!grown) {throw std::bad_alloc();}
            if(g_covered) {gizmo_gpu_free_shared(g_covered);}
            g_covered = grown;
            g_covered_capacity = NumPart;
        }
        g_covered_npart = NumPart;
        t_cov_done = MPI_Wtime();
        /* every buffer a collective below writes into is allocated here, before the first vote */
        send_counts.assign(NTask, 0);
        recv_counts.assign(NTask, 0);
        send_offsets.assign(NTask, 0);
        recv_offsets.assign(NTask, 0);
        ab_counts.assign(NTask, 0);
        ab_offsets.assign(NTask, 0);
        g_widen_allowed.assign(NTopleaves, 0.0f);
        g_growth_allowed.assign(NTopleaves, 0.0f);
        g_stale.assign(NTopleaves, 0);
        __atomic_store_n(&g_stale_count, 0, __ATOMIC_RELAXED);
        top_resident = srm_build_top_device(device_top);
        if(!top_resident) {
            device_top.release();
            g_map = &mode_b_topleaf_map_current();
            std::vector<ModeBHostNode> top_nodes;
            const int base = All.TreeNodeIndexBase;
            const ModeBHostNode *hnodes = (hv && hv->nodes) ? hv->nodes : nullptr;
            int hnum = hnodes ? hv->num_nodes : 0;
            if(hnum < NTopnodes && gpu_gravity_tree_host_aos_stale()) {
                top_nodes.resize(NTopnodes);
                const double start = MPI_Wtime();
                const int packed = gpu_mode_b_pack_top_nodes(top_nodes.data(), NTopnodes);
                top_host_view += MPI_Wtime() - start;
                if(packed == 0) {
                    hnodes = top_nodes.data();
                    hnum = NTopnodes;
                }
            }
            if(hnum < NTopnodes) {
                const double start = MPI_Wtime();
                const bool ready = gpu_gravity_tree_ensure_host_aos("source_reach_map_top");
                top_host_view += MPI_Wtime() - start;
                if(!ready) {throw std::bad_alloc();}
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(NTopleaves >= 4096)
#endif
            for(int t = 0; t < NTopleaves; t++) {
                const int no = DomainNodeIndex[t];
                const int off = no - base;
                double vmax_l, divvmax_l, len_l;
                if(hnodes && off >= 0 && off < hnum) {
                    vmax_l = hnodes[off].vmax;
                    divvmax_l = hnodes[off].divVmax;
                    len_l = hnodes[off].len;
                } else {
                    vmax_l = (double) Extnodes[no].vmax;
                    divvmax_l = (double) Extnodes[no].divVmax;
                    len_l = (double) Nodes[no].len;
                }
                /* top-leaf moment exchange syncs vmax/divVmax at build/refresh, force_update_hmax
                   exchanges raised top-leaf divVmax before hydro, and vmax is not raised until
                   post-hydro kicks; every rank rounds each leaf's bounds down to the same allowance
                   the owner's lists were tested with (or less) */
                /* Cap per-leaf drift allowances to a local multiple of each leaf's own scale.
                 * Nodes[no].len, Extnodes[no].vmax/divVmax, and g_lifetime_drift are replicated at
                 * top-leaf flush (any local excess before flush only makes the owner's cap slightly
                 * more conservative in source_reach_map_verdict(), which already marks the leaf stale). */
                const double raw_widen  = TREE_NODE_WIDENING_DELTA(vmax_l, g_lifetime_drift);
                const double raw_growth = divvmax_l * g_lifetime_drift;
                const double max_widen  = SOURCE_REACH_MAX_WIDEN_LEAF_MULT * len_l;
                g_widen_allowed[t]  = float_at_or_below(DMIN(raw_widen, max_widen));
                g_growth_allowed[t] = float_at_or_below(DMIN(raw_growth, SOURCE_REACH_MAX_GROWTH_ALLOWANCE));
            }
            /* pruning sizes of the replicated top-level tree, from the leaves up (children sit above their father in Nodes) */
            g_top_enclose.assign(NTopnodes, 0.0f);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(NTopnodes >= 8192)
#endif
            for(int k = 0; k < NTopnodes; k++) {
                const double len_k = (hnodes && k < hnum) ? hnodes[k].len : (double) Nodes[base + k].len;
                g_top_enclose[k] = float_at_or_above(0.5 * len_k);
            }
            for(int k = NTopnodes - 1; k >= 1; k--) {
                const int f = ((hnodes && k < hnum) ? hnodes[k].father : Nodes[base + k].u.d.father) - base;
                if(f < 0 || f >= NTopnodes) {continue;}
                double d = 0;
                if(hnodes && k < hnum && f < hnum) {
                    for(int c = 0; c < 3; c++) {d = DMAX(d, fabs(hnodes[k].center[c] - hnodes[f].center[c]));}
                } else {
                    for(int c = 0; c < 3; c++) {d = DMAX(d, fabs((double) Nodes[base + k].center[c] - (double) Nodes[base + f].center[c]));}
                }
                const double need = d + (double) g_top_enclose[k];
                if(need > (double) g_top_enclose[f]) {g_top_enclose[f] = float_at_or_above(need);}
            }
            /* Build compact host-RAM snapshot of replicated top-level tree for fast remote-leaf walks. */
            g_top_walk.resize((size_t) NTopnodes);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(NTopnodes >= 8192)
#endif
            for(int k = 0; k < NTopnodes; k++) {
                TopTreeWalkNode &tw = g_top_walk[(size_t) k];
                int nxt, sib;
                if(hnodes && k < hnum) {
                    const ModeBHostNode &hn = hnodes[k];
                    tw.center[0] = hn.center[0]; tw.center[1] = hn.center[1]; tw.center[2] = hn.center[2];
                    tw.half_len = 0.5 * hn.len;
                    nxt = hn.nextnode; sib = hn.sibling;
                } else {
                    const struct NODE &nd = Nodes[base + k];
                    tw.center[0] = (double) nd.center[0]; tw.center[1] = (double) nd.center[1]; tw.center[2] = (double) nd.center[2];
                    tw.half_len = 0.5 * (double) nd.len;
                    nxt = nd.u.d.nextnode; sib = nd.u.d.sibling;
                }
                tw.half_enclose = g_top_enclose[(size_t) k];
                tw.leaf = g_map->topleaf_of(base + k, base);
                tw.next_rel = (nxt >= base && nxt < base + NTopnodes) ? (nxt - base) : -1;
                tw.sib_rel  = (sib >= base && sib < base + NTopnodes) ? (sib - base) : -1;
            }
        }
        g_own.clear();
        g_leaf_to_own_slot.assign((size_t) NTopleaves, -1);
        {
            const int n_own = domain_collect_owned_topleaves(NULL, 0);
            std::vector<int> own_ids((size_t) n_own);
            const int wrote = (n_own > 0) ? domain_collect_owned_topleaves(own_ids.data(), n_own) : 0;
            g_own.reserve((size_t) wrote);
            for(int s = 0; s < wrote; s++) {
                const int t = own_ids[(size_t) s];
                const int off = DomainNodeIndex[t] - All.TreeNodeIndexBase;
                OwnLeaf own; own.leaf = t; own.half_len = float_at_or_below(g_top_walk[(size_t) off].half_len);
                own.recv_first = own.recv_end = 0;
                g_own.push_back(own);
                g_leaf_to_own_slot[(size_t) t] = s;
            }
        }
    } catch(const std::bad_alloc &) {ok = 0;}
    const bool device_backend = !gizmo_gpu_default_space_is_host();
    unsigned dec_mask = 0;
    long long local_pairs = 0;
    t_top_done = t_stage_done = t_lists_start = MPI_Wtime();
    unsigned local_decline = SRM_DEC_INIT;
    if(device_backend && ok == 2) {
        try {
            const double deadline = g_off_vol_censored ? t_wall0 + DMAX(4.0 * g_tb_local, 5.0) : -1.0;
            local_decline = srm_device_build_lists(send_counts, send_offsets, aborted_ids,
                                                   device_outgoing, deadline, top_resident ? device_top.walk : nullptr,
                                                   local_pairs, device_timing, all_admission[1] != 0, allow_seed);
        } catch(const std::bad_alloc &) {}
        t_device_attempt = MPI_Wtime() - t_lists_start;
    }
    if(device_top.total_bytes() > (16ULL << 20)) {device_top.release();}
    t_lists_done = MPI_Wtime();
    bool dev_vote_fused = false;
    int dev_vote_ok_all = 2;
    bool dev_vote_has_abort = false;
    if(device_backend) {
        unsigned vote_bits = (local_decline & SRM_DEC_MASK_BITS)
                           | ((ok <= 0) ? SRM_DEC_VOTE_OK_ZERO : 0u)
                           | ((ok == 1) ? SRM_DEC_VOTE_OK_ONE : 0u)
                           | (!aborted_ids.empty() ? SRM_DEC_VOTE_HAS_ABORT : 0u);
        unsigned vote_out = 0u;
        MPI_Allreduce(&vote_bits, &vote_out, 1, MPI_UNSIGNED, MPI_BOR, MPI_COMM_WORLD);
        t_decline_vote = MPI_Wtime() - t_lists_done;
        dec_mask = vote_out & SRM_DEC_MASK_BITS;
        device_lists = (dec_mask == 0u);
        if(device_lists) {
            dev_vote_fused = true;
            dev_vote_ok_all = (vote_out & SRM_DEC_VOTE_OK_ZERO) ? 0
                            : ((vote_out & SRM_DEC_VOTE_OK_ONE) ? 1 : 2);
            dev_vote_has_abort = (vote_out & SRM_DEC_VOTE_HAS_ABORT) != 0u;
        }
    }
    if(!device_lists) {
        g_srm_device_outgoing.release_unexposed();
        g_srm_contributions.release();
    }
    try {
        if(!device_lists && ok == 2) {
            aborted_ids.clear();
            std::fill(send_counts.begin(), send_counts.end(), 0);
            std::fill(send_offsets.begin(), send_offsets.end(), 0);
            const bool host_lists_ready = hv && hv->nodes && hv->nextnode && hv->father &&
                hv->tree_base == All.TreeNodeIndexBase && hv->tree_slots >= All.TreeParticleSlots;
            if(!host_lists_ready) {
                const double start = MPI_Wtime();
                const bool ready = gpu_gravity_tree_ensure_host_aos("source_reach_map_build");
                lists_host_view += MPI_Wtime() - start;
                if(!ready) {throw std::bad_alloc();}
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(g_covered_npart >= 8192)
#endif
            for(int i = 0; i < g_covered_npart; i++) {g_covered[i] = -1.0f;}
#ifdef _OPENMP
            std::vector<std::vector<SourceReachEntry>> per_thread(omp_get_max_threads());
#else
            std::vector<std::vector<SourceReachEntry>> per_thread(1);
#endif
            std::vector<unsigned char> aborted(g_own.size(), 0);
            t_lists_start = t_stage_done = MPI_Wtime();
            const int lists = build_own_lists(per_thread, hv, aborted, t_wall0, t_stage_done);
            t_lists_done = MPI_Wtime();
            /* Retain the replicated top-tree walk: the GPU sender uploads this
             * exact build snapshot and caches it by the generation tuple. */
            if(lists == 1) {ok = 0;} else if(lists == 2 && ok > 1) {ok = 1;}
            if(ok >= 2) {
                for(size_t s = 0; s < g_own.size(); s++) {if(aborted[s]) {aborted_ids.push_back(g_own[s].leaf);}}
                const int nthr = (int) per_thread.size();
                size_t total = 0;
                for(int tid = 0; tid < nthr; tid++) {total += per_thread[tid].size();}
                /* Count destination buckets per thread in parallel and scatter directly into outgoing
                 * (avoids both the intermediate `sent` copy and single-threaded destination packing). */
                std::vector<long long> per_thr_dest((size_t) nthr * (size_t) NTask, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(total >= 4096 && nthr > 1)
#endif
                for(int tid = 0; tid < nthr; tid++) {
                    long long *cnt = &per_thr_dest[(size_t) tid * (size_t) NTask];
                    for(const auto &e : per_thread[tid]) {cnt[DomainTask[e.u_leaf]]++;}
                }
                std::vector<long long> per_dest(NTask, 0);
                for(int r = 0; r < NTask; r++) {
                    long long s = 0;
                    for(int tid = 0; tid < nthr; tid++) {s += per_thr_dest[(size_t) tid * (size_t) NTask + (size_t) r];}
                    per_dest[r] = s;
                }
                long long off = 0;
                for(int r = 0; r < NTask; r++) {
                    if(per_dest[r] * (long long) sizeof(SourceReachEntry) > (long long) INT_MAX || off * (long long) sizeof(SourceReachEntry) > (long long) INT_MAX) {ok = 0;}
                    send_counts[r] = (int) (per_dest[r] * (long long) sizeof(SourceReachEntry));
                    send_offsets[r] = (int) (off * (long long) sizeof(SourceReachEntry));
                    off += per_dest[r];
                }
                if(ok >= 2) {
                    outgoing.resize(total);
                    std::vector<long long> thr_cursor((size_t) nthr * (size_t) NTask, 0);
                    long long run_off = 0;
                    for(int r = 0; r < NTask; r++) {
                        for(int tid = 0; tid < nthr; tid++) {
                            thr_cursor[(size_t) tid * (size_t) NTask + (size_t) r] = run_off;
                            run_off += per_thr_dest[(size_t) tid * (size_t) NTask + (size_t) r];
                        }
                    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(total >= 4096 && nthr > 1)
#endif
                    for(int tid = 0; tid < nthr; tid++) {
                        long long *cur = &thr_cursor[(size_t) tid * (size_t) NTask];
                        for(const auto &e : per_thread[tid]) {outgoing[cur[DomainTask[e.u_leaf]]++] = e;}
                        std::vector<SourceReachEntry>().swap(per_thread[tid]);
                    }
                }
            }
        }
    } catch(const std::bad_alloc &) {ok = 0;}

    /* every rank agrees before any data moves: one rank that could not build its lists turns the map off everywhere; the
       same vote carries the largest count of leaves a rank left on the node bound for their fan-out */
    const double t_pre_count = MPI_Wtime();
    const int n_aborted = (int) aborted_ids.size();
    if(dev_vote_fused) {
        ok_all = dev_vote_ok_all;
        if(ok_all < 2) {build_failed(ok_all, t_call, dec_mask); return;}
        if(dev_vote_has_abort) {MPI_Allgather(&n_aborted, 1, MPI_INT, ab_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);}
    } else {
        int vote[2] = {ok, -n_aborted}, vote_all[2] = {0, 0};
        MPI_Allreduce(vote, vote_all, 2, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        ok_all = vote_all[0];
        if(ok_all < 2) {build_failed(ok_all, t_call, dec_mask); return;}
        if(vote_all[1] < 0) {MPI_Allgather(&n_aborted, 1, MPI_INT, ab_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);}
    }
    long long ab_total = 0;
    for(int r = 0; r < NTask; r++) {ab_offsets[r] = (ab_total < (long long) INT_MAX) ? (int) ab_total : INT_MAX; ab_total += ab_counts[r];}
    const double t_count_start = MPI_Wtime();
    MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    const double t_count_end = MPI_Wtime();
    long long recv_bytes = 0;
    for(int r = 0; r < NTask; r++) {
        recv_offsets[r] = (int) recv_bytes;
        recv_bytes += recv_counts[r];
        if(recv_bytes > (long long) INT_MAX) {ok = 0; break;}
    }
    int local_active_peers = 0;
    for(int r = 0; r < NTask; r++) {
        if(r != ThisTask && (send_counts[r] > 0 || recv_counts[r] > 0)) {local_active_peers++;}
    }
    SrmReceiveWorkspace device_recv;
    int direct_local = 0, direct_all = 0;
    int max_active_peers = 0;
    bool fused_recv_vote_done = false;
    if(device_lists && gizmo_mpi_gpu_direct_enabled()) {
        try {
            if(ab_total > (long long) INT_MAX) {ok = 0;}
            else if(ab_total > 0) {ab_all.resize((size_t) ab_total);}
        } catch(const std::bad_alloc &) {ok = 0;}
        try {
            direct_local = (ok == 2) && device_recv.allocate((int) (recv_bytes / sizeof(SourceReachEntry)));
        } catch(const std::bad_alloc &) {direct_local = 0;}
        int dvote_in[3] = {ok, direct_local, -local_active_peers};
        int dvote_out[3] = {0, 0, 0};
        MPI_Allreduce(dvote_in, dvote_out, 3, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        ok_all = dvote_out[0];
        direct_all = dvote_out[1];
        max_active_peers = -dvote_out[2];
        if(direct_all) {
            fused_recv_vote_done = true;
            if(ok_all < 2) {build_failed(ok_all, t_call, dec_mask); return;}
        }
    }
    if(!direct_all) {
        device_recv.release();
        g_srm_device_incoming.release_unexposed();
    }
    std::vector<MPI_Request> p2p_reqs;
    if(!fused_recv_vote_done) {
        try {
            if(ok) {
                if(!direct_all) {
                    if(device_lists) {
                        const size_t bytes = (size_t) send_offsets.back() + (size_t) send_counts.back();
                        outgoing.resize(bytes / sizeof(SourceReachEntry));
                        if(bytes && !gizmo_gpu_copy_from_device_staged(outgoing.data(), device_outgoing, bytes)) {ok = 0;}
                        g_srm_device_outgoing.release_unexposed();
                    }
                    g_recv.resize((size_t) (recv_bytes / sizeof(SourceReachEntry)));
                }
                if(!direct_all && NTask > 128) {
                    const uint64_t n_reqs = gizmo_mpi_alltoallv_p2p_req_count(send_counts.data(), recv_counts.data(), 1, MPI_COMM_WORLD);
                    if(n_reqs > (uint64_t) INT_MAX) {ok = 0;}
                    else if(n_reqs > 0) {p2p_reqs.resize((size_t) n_reqs);}
                }
                if(ab_total > (long long) INT_MAX) {ok = 0;} else if(ab_total > 0 && ab_all.size() != (size_t) ab_total) {ab_all.resize((size_t) ab_total);}
            }
        } catch(const std::bad_alloc &) {ok = 0;}
        /* Rank-uniform vote on both build status (min ok) and exchange density (max active peers)
         * so every rank selects the exact same transport (collective vs sparse P2P). */
        int vote_in[2] = {ok, -local_active_peers}, vote_out[2] = {0, 0};
        MPI_Allreduce(vote_in, vote_out, 2, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        ok_all = vote_out[0];
        max_active_peers = -vote_out[1];
        if(ok_all < 2) {build_failed(ok_all, t_call, dec_mask); return;}
    }
    if(ab_total > 0) {   /* rank-uniform: every rank holds the same ab_counts */
        MPI_Allgatherv(aborted_ids.data(), n_aborted, MPI_INT, ab_all.data(), ab_counts.data(), ab_offsets.data(), MPI_INT, MPI_COMM_WORLD);
        for(int t : ab_all) {
            if(t < 0 || t >= NTopleaves || g_stale[(size_t) t]) {continue;}
            /* Mark permanent fan-out exclusion on node bound without inflating g_stale_count
             * (which drives the post-density 5% refresh trigger for newly drifted/widened leaves). */
            g_stale[(size_t) t] = (unsigned char) 2;
        }
        if(ThisTask == 0) {printf("source-reach map: %lld top leaves left on the node bound (lists to more than %lld leaves)\n", ab_total, SRM_BUILD_MAX_DESTS_PER_LEAF); fflush(stdout);}
    }
    const bool use_collective = (NTask <= 128) || (max_active_peers * 4 >= NTask);
    t_counts_done = MPI_Wtime();
    if(direct_all) {
        if(send_offsets.back() || send_counts.back()) {g_srm_device_outgoing.exposed = true;}
        if(recv_bytes) {g_srm_device_incoming.exposed = true;}
        srm_exchange_device(device_outgoing, device_recv.wire, send_counts, send_offsets, recv_counts, recv_offsets);
    } else if(use_collective) {
        std::vector<MPI_Request>().swap(p2p_reqs);
        MPI_Alltoallv(outgoing.data(), send_counts.data(), send_offsets.data(), MPI_BYTE,
                      g_recv.data(), recv_counts.data(), recv_offsets.data(), MPI_BYTE, MPI_COMM_WORLD);
    } else {
        gizmo_mpi_alltoallv_p2p_with_reqs(outgoing.data(), send_counts.data(), send_offsets.data(),
                                          g_recv.data(), recv_counts.data(), recv_offsets.data(),
                                          1, MPI_COMM_WORLD,
                                          p2p_reqs.empty() ? NULL : p2p_reqs.data(), (int) p2p_reqs.size());
        std::vector<MPI_Request>().swap(p2p_reqs);
    }
    t_exchange_done = MPI_Wtime();
    std::vector<SourceReachEntry>().swap(outgoing);
    int device_installed = 0;
    if(direct_all) {
        /* A recoverable install failure can stage the completed wire. A
         * visibility failure makes that wire unusable on either path. */
        const bool visible = !recv_bytes || srm_device_receive_visible();
        const int installed_local = visible ? (int) srm_install_device_recv(device_recv) : -1;
        MPI_Allreduce(&installed_local, &device_installed, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if(device_installed < 0) {build_failed(0, t_call); return;}
        if(device_installed) {
            for(size_t slot = 0; slot < g_own.size(); ++slot) {
                g_own[slot].recv_first = device_recv.host_offsets[slot];
                g_own[slot].recv_end = device_recv.host_offsets[slot + 1];
            }
            std::swap(g_device_receive.entries, device_recv.csr.entries);
            std::swap(g_device_receive.offsets, device_recv.csr.offsets);
            g_device_receive.count = device_recv.csr.count;
            g_recv.clear();
            g_recv_host_ready.store(g_device_receive.count == 0, std::memory_order_relaxed);
        } else {
            int staged_local = 1, staged_all = 0;
            try {
                g_recv.resize((size_t) (recv_bytes / sizeof(SourceReachEntry)));
                if(recv_bytes) {staged_local = gizmo_gpu_copy_from_device_staged(g_recv.data(), device_recv.wire, (size_t) recv_bytes);}
            } catch(const std::bad_alloc &) {staged_local = 0;}
            MPI_Allreduce(&staged_local, &staged_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            if(!staged_all) {build_failed(0, t_call); return;}
        }
    }
    if(!device_installed) {
        const size_t n_recv = g_recv.size();
        const int n_own = (int) g_own.size();
        bool bucketed = false;
        if(n_recv >= 4096 && n_own > 0 && NTopleaves > 0) {
            try {
                /* O(N) bucket scatter by own-leaf slot (reusing g_leaf_to_own_slot) + parallel per-leaf sort by t_leaf. */
                const std::vector<int> &leaf_slot = g_leaf_to_own_slot;
                std::vector<long long> bcnt((size_t) n_own, 0);
                long long acc = 0;
                std::vector<SourceReachEntry> sorted_recv;
#ifdef _OPENMP
                const int nthr_b = omp_get_max_threads();
                if(n_recv >= 16384 && nthr_b > 1 && (size_t) nthr_b * (size_t) n_own <= (1ULL << 20)) {
                    /* Fixed logical chunk partition (nchunks == nthr_b): pass 1 counts per chunk, the
                     * serial prefix sum assigns disjoint per-(chunk, slot) write cursors outside the
                     * parallel region, and pass 2 scatters with identical chunk boundaries (immune to
                     * OpenMP team-size variation and outer-accumulator miscompilation in omp single). */
                    const int nchunks = nthr_b;
                    std::vector<long long> thr_cnt((size_t) nchunks * (size_t) n_own, 0);
                    std::vector<long long> thr_cur((size_t) nchunks * (size_t) n_own, 0);
#pragma omp parallel for schedule(static, 1) num_threads(nchunks)
                    for(int c = 0; c < nchunks; c++) {
                        const size_t i0 = (n_recv * (size_t) c) / (size_t) nchunks;
                        const size_t i1 = (n_recv * (size_t) (c + 1)) / (size_t) nchunks;
                        long long *lc = &thr_cnt[(size_t) c * (size_t) n_own];
                        for(size_t i = i0; i < i1; i++) {
                            const int ul = g_recv[i].u_leaf;
                            if(ul >= 0 && ul < NTopleaves) {
                                const int s = leaf_slot[ul];
                                if(s >= 0) {lc[s]++;}
                            }
                        }
                    }
                    for(int s = 0; s < n_own; s++) {
                        g_own[s].recv_first = acc;
                        for(int c = 0; c < nchunks; c++) {
                            thr_cur[(size_t) c * (size_t) n_own + (size_t) s] = acc;
                            acc += thr_cnt[(size_t) c * (size_t) n_own + (size_t) s];
                        }
                        g_own[s].recv_end = acc;
                    }
                    sorted_recv.resize((size_t) acc);
#pragma omp parallel for schedule(static, 1) num_threads(nchunks)
                    for(int c = 0; c < nchunks; c++) {
                        const size_t i0 = (n_recv * (size_t) c) / (size_t) nchunks;
                        const size_t i1 = (n_recv * (size_t) (c + 1)) / (size_t) nchunks;
                        long long *lcur = &thr_cur[(size_t) c * (size_t) n_own];
                        for(size_t i = i0; i < i1; i++) {
                            const int ul = g_recv[i].u_leaf;
                            if(ul >= 0 && ul < NTopleaves) {
                                const int s = leaf_slot[ul];
                                if(s >= 0) {sorted_recv[(size_t) (lcur[s]++)] = g_recv[i];}
                            }
                        }
                    }
                } else
#endif
                {
                    const int threaded_atomic = (n_recv >= 16384) ? 1 : 0;
                    (void) threaded_atomic;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threaded_atomic)
#endif
                    for(long long i = 0; i < (long long) n_recv; i++) {
                        const int ul = g_recv[(size_t) i].u_leaf;
                        if(ul >= 0 && ul < NTopleaves) {
                            const int s = leaf_slot[(size_t) ul];
                            if(s >= 0) {__atomic_fetch_add(&bcnt[(size_t) s], 1LL, __ATOMIC_RELAXED);}
                        }
                    }
                    for(int s = 0; s < n_own; s++) {
                        g_own[s].recv_first = acc;
                        acc += bcnt[(size_t) s];
                        bcnt[(size_t) s] = g_own[s].recv_first;   /* now the slot's cursor */
                        g_own[s].recv_end = acc;
                    }
                    sorted_recv.resize((size_t) acc);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threaded_atomic)
#endif
                    for(long long i = 0; i < (long long) n_recv; i++) {
                        const int ul = g_recv[(size_t) i].u_leaf;
                        if(ul >= 0 && ul < NTopleaves) {
                            const int s = leaf_slot[(size_t) ul];
                            if(s >= 0) {sorted_recv[(size_t) __atomic_fetch_add(&bcnt[(size_t) s], 1LL, __ATOMIC_RELAXED)] = g_recv[(size_t) i];}
                        }
                    }
                }
                g_recv.swap(sorted_recv);
                std::vector<SourceReachEntry>().swap(sorted_recv);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
                for(int s = 0; s < n_own; s++) {
                    const long long f = g_own[s].recv_first, e = g_own[s].recv_end;
                    if(e - f > 1) {
                        std::sort(g_recv.begin() + f, g_recv.begin() + e,
                                  [](const SourceReachEntry &a, const SourceReachEntry &b) {return a.t_leaf < b.t_leaf;});
                    }
                }
                bucketed = true;
            } catch(const std::bad_alloc &) {
                bucketed = false;
            }
        }
        if(!bucketed) {
            std::sort(g_recv.begin(), g_recv.end(), by_u_then_t);
            long long a = 0;
            for(auto &own : g_own) {
                while(a < (long long) g_recv.size() && g_recv[a].u_leaf < own.leaf) {a++;}
                own.recv_first = a;
                while(a < (long long) g_recv.size() && g_recv[a].u_leaf == own.leaf) {a++;}
                own.recv_end = a;
            }
        }
    }
    t_install_done = MPI_Wtime();
    if(!g_map_this_tree && g_n_tree > 0) {
        /* This tree ran unmapped up to its first successful map build: commit its
         * unmapped rate to the baseline now (never on a moment refresh or failed build). */
        g_E_off_last = g_E_tree; g_n_off_last = g_n_tree; g_E_tree = 0; g_n_tree = 0;
        g_off_censored = g_cur_censored; g_cur_censored = 0;
        g_off_vol_censored = g_cur_vol_censored; g_cur_vol_censored = 0;
    }
    g_valid = 1;
    g_build_gen++;
    g_split_prep_cache.valid = 0;
    g_build_hmax_gen = force_hmax_refresh_generation();
    for(auto &sample : g_decay_samples) {sample = {};}
    g_decay_use_seq = 0;
    const double t_build = MPI_Wtime() - t_call;
    g_b_local = g_map_this_tree ? g_b_local + t_build : t_build;   /* every map build of this tree (moment refreshes too) */
    const double list_work = device_lists ? 0.0 : t_lists_done - t_stage_done;
    const double times[] = {g_b_local, list_work, -list_work, t_exchange_done - t_counts_done,
                            (double) local_pairs, t_device_attempt, -t_device_attempt,
                            device_timing.reuse_declined ? 1. : 0., (double) device_timing.reused};
    double maxima[sizeof(times) / sizeof(times[0])];
    MPI_Allreduce(times, maxima, (int)(sizeof(times) / sizeof(times[0])), MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    g_B_all = maxima[0];
    g_b_dirty = 0;
    g_map_this_tree = 1;
    // The wire is exact on every rank, with or without cached work. After a
    // geometry or coverage decline, cold-start the cache uniformly next time.
    if(!g_srm_contributions.packed || maxima[7] > 0.) {g_srm_contributions.release();}
    else {
        g_srm_contributions.valid = true;
        g_srm_contributions.packed = false;
    }
    if(ThisTask == 0) {
        static unsigned long long builds = 0;
        static double view_ensure = 0, vote = 0, cov_reset = 0, top_walk = 0;
        static double stage_p = 0, own_lists = 0, counts = 0, exchange = 0, install = 0;
        static double lists_skew = 0, exchange_max = 0, max_pairs = 0;
        static SrmDeviceListTiming device_parts;
        static double device_attempt = 0, device_max = 0, device_min = 0;
        static double decline_vote = 0, pre_count_admit = 0, count_alltoall = 0, recv_admit = 0;
        static double host_pack = 0, list_setup = 0;
        static unsigned long long seeds_offered = 0, seeds_saved = 0;
        static unsigned long long cache_probes = 0, cache_declines = 0, cache_rows = 0, cache_peak_rows = 0;
        static unsigned long long gpu_lists = 0, gpu_direct = 0, gpu_install = 0;
        gpu_lists += device_lists;
        gpu_direct += direct_all;
        gpu_install += device_installed;
        ++builds;
        cache_probes += device_timing.reuse_probed;
        seeds_offered += device_timing.seed_offered;
        seeds_saved += device_timing.seed_saved;
        cache_declines += maxima[7] > 0.;
        cache_rows += (unsigned long long)device_timing.reused;
        cache_peak_rows += (unsigned long long)maxima[8];
        view_ensure += t_view_done - t_call + top_host_view + lists_host_view;
        vote += t_vote_done - t_view_done;
        cov_reset += t_cov_done - t_vote_done;
        top_walk += t_top_done - t_cov_done - top_host_view;
        stage_p += t_stage_done - t_lists_start;
        own_lists += list_work;
        const double host_stage_s = t_stage_done - t_lists_start;
        const double host_pack_s = device_lists ? 0. : t_pre_count - t_lists_done;
        host_pack += host_pack_s;
        list_setup += t_pre_count - t_top_done - t_device_attempt - t_decline_vote
                    - host_stage_s - list_work - host_pack_s - lists_host_view;
        const double pre_count_s = t_count_start - t_pre_count;
        const double count_alltoall_s = t_count_end - t_count_start;
        const double recv_admit_s = t_counts_done - t_count_end;
        counts += pre_count_s + count_alltoall_s + recv_admit_s;
        pre_count_admit += pre_count_s;
        count_alltoall += count_alltoall_s;
        recv_admit += recv_admit_s;
        device_attempt += t_device_attempt;
        device_max += maxima[5];
        device_min -= maxima[6];
        decline_vote += t_decline_vote;
        device_parts.gather_cover += device_timing.gather_cover;
        device_parts.candidate_enum += device_timing.candidate_enum;
        device_parts.route_index += device_timing.route_index;
        device_parts.d2h_counts += device_timing.d2h_counts;
        lists_skew += maxima[1] + maxima[2];
        exchange_max += maxima[3];
        max_pairs = std::max(max_pairs, maxima[4]);
        exchange += t_exchange_done - t_counts_done;
        install += t_install_done - t_exchange_done;
        if(builds == 1 || builds % 20 == 0 || dec_mask) {
            printf("..srm_build_split builds=%llu view_ensure=%.6f vote=%.6f cov_reset=%.6f top_walk=%.6f "
                   "stage_p=%.6f own_lists=%.6f counts=%.6f exchange=%.6f install=%.6f "
                   "lists_skew=%.6f exchange_max=%.6f gpu_lists=%llu gpu_direct=%llu gpu_install=%llu dec_mask=0x%03x max_pairs=%.0f (cumulative seconds)\n",
                   builds, view_ensure, vote, cov_reset, top_walk, stage_p, own_lists, counts, exchange, install,
                   lists_skew, exchange_max, gpu_lists, gpu_direct, gpu_install, dec_mask, max_pairs);
            printf("..srm_device_split builds=%llu attempt_r0=%.6f attempt_max=%.6f attempt_min=%.6f "
                   "gather_cover=%.6f candidate_enum=%.6f route_index=%.6f d2h_counts=%.6f "
                   "decline_vote=%.6f pre_count_admit=%.6f count_alltoall=%.6f recv_admit=%.6f "
                   "list_setup=%.6f host_pack=%.6f (cumulative seconds)\n",
                   builds, device_attempt, device_max, device_min, device_parts.gather_cover,
                   device_parts.candidate_enum, device_parts.route_index, device_parts.d2h_counts,
                   decline_vote, pre_count_admit, count_alltoall, recv_admit, list_setup, host_pack);
            printf("..srm_contribution_cache builds=%llu seeds_offered_r0=%llu seeds_saved_r0=%llu "
                   "probes_r0=%llu declines_any=%llu reused_r0=%llu reused_max_sum=%llu\n",
                   builds, seeds_offered, seeds_saved, cache_probes, cache_declines, cache_rows, cache_peak_rows);
        }
    }
}

} /* namespace */

/* a tree build starts here, or the tree is freed: only a completed build or moment refresh re-arms the deferred build */
void source_reach_map_invalidate(void)
{
    g_srm_contributions.release();
    g_srm_preflight_cache.release();
    gx_sender_invalidate_srm_recv();
    g_valid = 0;
    g_build_gen++;
    g_split_prep_cache.valid = 0;
    g_tree_ti = -1;
    g_tree_hmax_gen = -1;
    g_t_tree0 = MPI_Wtime();
}


void source_reach_map_build(int usable)
{
    gx_sender_invalidate_srm_recv();
    g_valid = 0;
    g_now_ti = -1;
    const double t_call = MPI_Wtime();
    const long tree_gen = force_treebuild_generation();
    if(tree_gen != g_last_tree_gen) {   /* rank-uniform: new tree topology (not a moment refresh); close the last tree's account */
        /* Startup can rebuild more than once at the same sync point (e.g.
         * after the first light domain decomposition). */
        g_tree_build_is_warm = tree_gen >= 3 && All.NumCurrentTiStep > 1;
        g_tb_local = (g_t_tree0 >= 0.0 && t_call > g_t_tree0) ? (t_call - g_t_tree0) : 0.0;
        if(g_b_dirty) {
            /* Publish cumulative build/attempt cost if a build or failed attempt ran after the last discovery vote. */
            double b_all = g_b_local;
            MPI_Allreduce(&g_b_local, &b_all, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            g_B_all = b_all;
            g_b_dirty = 0;
        }
        if(g_map_this_tree) {
            if(g_n_tree > 0) {
                const int skip_once = g_off_censored; g_off_censored = 0;
                g_unused_mapped_trees = 0;
                /* saved = the imbalance the same discoveries had without the map, at the unmapped rate, minus what they had with it */
                const double saved = ((g_n_off_last > 0) ? g_E_off_last / g_n_off_last : 0.0) * g_n_tree - g_E_tree;
                /* the map did not save more than it cost: drop it.
                   A no-map rate that is only a lower bound (a time-stopped cold call) skips this decision once -- the first
                   mapped tree with measured discoveries -- and is then used as it stands. If the prior baseline came from a
                   volume-aborted cold call, require g_vol_censored_release_backoff consecutive mapped trees with
                   !(saved > g_B_all) before releasing the latch, then clear g_E_nogain to 0.0 (not the truncated
                   g_E_off_last) so the next unmapped tree runs without the time-budget cold probe and re-enables the map
                   whenever real unmapped imbalance exceeds g_B_all. Hard memory-safety envelope aborts stay armed
                   independently in ghost_exchange.cc and back off the next release. */
                if(g_off_vol_censored && g_B_all > DMAX(2.0 * g_tb_all, 4.0)) {
                    /* the map's own cost per tree is beyond twice the tree build and several seconds, which no unmeasured
                       baseline can justify (`saved` is extrapolated from that baseline). Allow an earlier probe for
                       these expensive builds while retaining backoff after repeated floods. */
                    const int cost_thresh = std::max(1, std::min(16, g_vol_censored_release_backoff /
                        srm_release_initial()));
                    g_vol_censored_nogain_trees++;
                    if(g_vol_censored_nogain_trees >= cost_thresh) {
                        g_wanted = 0;
                        g_off_vol_censored = 0;
                        g_vol_censored_nogain_trees = 0;
                        g_E_nogain = 0.0;
                        if(ThisTask == 0) {printf("source-reach map: off (cost %g s per tree > twice the tree build %g s, unmeasured baseline)\n", g_B_all, g_tb_all); fflush(stdout);}
                    }
                } else if(g_off_vol_censored && g_B_all <= DMAX(0.25 * g_tb_all, 0.05) && g_B_all < 0.15) {
                    /* The probe stopped on volume, so its rate cannot price the flood.
                     * Keep the map while the cost of preventing that flood is low. */
                    g_vol_censored_nogain_trees = 0;
                } else if(!(saved > g_B_all) && !skip_once) {
                    if(g_off_vol_censored) {
                        g_vol_censored_nogain_trees++;
                        if(g_vol_censored_nogain_trees >= g_vol_censored_release_backoff) {
                            g_wanted = 0;
                            g_off_vol_censored = 0;
                            g_vol_censored_nogain_trees = 0;
                            g_E_nogain = 0.0;
                            if(ThisTask == 0) {printf("source-reach map: off (saved %g s, cost %g s per tree; measuring unmapped baseline)\n", saved, g_B_all); fflush(stdout);}
                        }
                    } else {
                        g_wanted = 0;
                        g_E_nogain = g_E_off_last;
                        if(ThisTask == 0) {printf("source-reach map: off (saved %g s, cost %g s per tree)\n", saved, g_B_all); fflush(stdout);}
                    }
                } else if(saved > g_B_all) {
                    g_vol_censored_nogain_trees = 0;
                }
            } else {
                /* Zero symmetric discoveries ran on this tree: no evidence that the map failed to save
                 * time, and do not consume g_off_censored without a measured discovery sample. Only turn
                 * off g_wanted after two consecutive unused mapped trees, leaving g_E_nogain untouched
                 * so the cold probe stays armed if symmetric discoveries resume. */
                g_unused_mapped_trees++;
                if(g_unused_mapped_trees >= 2) {
                    g_wanted = 0;
                    g_unused_mapped_trees = 0;
                    if(ThisTask == 0) {printf("source-reach map: off (2 consecutive trees with zero symmetric discoveries)\n"); fflush(stdout);}
                }
            }
        } else if(g_n_tree > 0) {
            g_unused_mapped_trees = 0;
            g_E_off_last = g_E_tree; g_n_off_last = g_n_tree;
            g_off_censored = g_cur_censored; g_off_vol_censored = g_cur_vol_censored;
            if(!g_cur_vol_censored) {
                g_vol_censored_release_backoff = 0;
            }
        }
        g_cur_censored = 0;
        g_cur_vol_censored = 0;
        g_E_tree = 0; g_n_tree = 0; g_map_this_tree = 0;
        g_last_tree_gen = tree_gen;
    }
    g_tree_ti = All.Ti_Current; g_tree_usable = usable;
    g_tree_hmax_gen = force_hmax_refresh_generation();
    if(!g_wanted || g_srm_contributions.tick != All.Ti_Current) {g_srm_contributions.release();}
    /* Defer the map build until the first SYMMETRIC discovery (or end of hydro at this
     * All.Ti_Current): density() is ONEWAY and force_update_hmax() updates KernelRadius
     * and divVmax right after, so building pre-density would both waste a build and
     * leave most leaves marked stale before the very first SYMMETRIC corridor walk. */
    release_all();
}

int source_reach_map_build_is_due(void)
{
    return (g_wanted && g_tree_ti == All.Ti_Current
            && (!g_valid || force_hmax_refresh_generation() != g_build_hmax_gen)) ? 1 : 0;
}

void source_reach_map_build_if_due(void)
{
    if(!g_wanted || g_tree_ti != All.Ti_Current) {return;}   /* rank-uniform */
    if(!g_valid) {
        const double t_srm = my_second();
        const double child0_srm = CPU_ChildCharged;
        /* Only seed the same-tick contribution cache if force_update_hmax() has not yet
         * run since source_reach_map_build() (e.g. a pre-density SYMMETRIC loop). */
        const bool allow_seed = (force_hmax_refresh_generation() == g_tree_hmax_gen);
        gpu_top_bounds_drain_async();
        build_now(g_tree_usable, /*try_contributions=*/false, allow_seed);
        cpu_charge_child(CPU_TREEBUILD, cpu_minus_children(timediff(t_srm, my_second()), child0_srm));
        return;
    }
    /* Already built at this All.Ti_Current (e.g. an earlier SYMMETRIC loop ran before density()):
     * only check for stale leaves after force_update_hmax() advances the hmax generation, so an
     * immediate cold-probe retry or repeated pre-density call neither adds a reduction nor consumes
     * the post-density refresh opportunity. Gate the second full build on >= 5% stale top leaves so
     * a tiny-N step with a few stale leaves stays on the conservative node bound instead of rescanning. */
    if(force_hmax_refresh_generation() == g_build_hmax_gen) {return;}
    if(All.TotNumPart <= 0 ||
       (long long) GlobNumForceUpdate * SRM_STALE_REFRESH_ACTIVE_INV_FRAC < (long long) All.TotNumPart) {
        g_tree_ti = -1;
        g_srm_contributions.release();
        return;
    }
    const double t_srm = my_second();
    const double child0_srm = CPU_ChildCharged;
    int stale_local = __atomic_load_n(&g_stale_count, __ATOMIC_RELAXED);
    int stale_any = 0;
    MPI_Allreduce(&stale_local, &stale_any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    g_tree_ti = -1;   /* at most one stale-refresh per treebuild timestamp */
    /* Every rank normally holds the full stale set after the hmax exchange; MPI_MAX guarantees a
     * rank-uniform decision in the device-cap corner case (defensive path if built pre-density). */
    if(NTopleaves > 0 && (long long) stale_any * SRM_STALE_REFRESH_INV_FRAC >= (long long) NTopleaves) {
        // Use the existing world stale vote to avoid a cache attempt when
        // most leaves need fresh work. Native and host list votes are unchanged.
        gpu_top_bounds_drain_async();
        build_now(g_tree_usable, 2LL * stale_any <= NTopleaves);
    } else {
        g_srm_contributions.release();
    }
    cpu_charge_child(CPU_TREEBUILD, cpu_minus_children(timediff(t_srm, my_second()), child0_srm));
}

void source_reach_map_drop(void)
{
    g_srm_contributions.release();
    /* Drop any cached map and disarm deferred builds at All.Ti_Current without altering
     * the open tree's timing/gate account (e.g. after Hermite corrector rewrites P[i].Pos). */
    release_all();
    g_build_gen++;
    g_split_prep_cache.valid = 0;
    g_tree_ti = -1;
}

void source_reach_map_build_if_due_no_discovery(void)
{
    /* End-of-hydro fallback: skip when an unmapped tree already ran discoveries (which may have
     * just turned g_wanted on) so we do not build right before tree close with zero mapped
     * discoveries; a mapped tree that just refreshed moments still rebuilds. */
    if(g_map_this_tree || g_n_tree == 0) {source_reach_map_build_if_due();}
    // No later hydro refresh needs this proof. Retain only the published map.
    g_srm_contributions.release();
}

double source_reach_map_cold_budget(void)
{
    if(g_valid || g_tree_ti != All.Ti_Current || g_E_nogain >= 0) {return -1.0;}
    return (g_b_local >= 0) ? g_b_local : g_tb_local;   /* what the map would cost: its last build, or the tree build it is part of */
}

int source_reach_map_can_build_now(void)
{
    return (!g_valid && g_tree_ti == All.Ti_Current) ? 1 : 0;
}

void source_reach_map_gate_fill(long long *v, double t_discovery, int stopped, long long n_queries)
{
    v[0] = -vote_us(t_discovery);                            /* -> slowest rank */
    v[1] = vote_us(t_discovery);                             /* -> fastest rank */
    v[2] = -vote_us(g_tb_local);                             /* -> slowest tree build */
    v[3] = (g_b_local < 0) ? 1 : -vote_us(g_b_local);        /* -> slowest map build; 1 = never built */
    v[4] = (stopped > 0) ? -(long long)stopped : 0;          /* -1 = time-stopped cold walk; -2 = volume-stopped before Alltoallv */
    v[5] = -(n_queries > 0 ? n_queries : 0);                 /* -> the largest per-rank query count */
}

void source_reach_map_gate_apply(const long long *a, int symmetric)
{
    if(!symmetric) {return;}
    const double tmax = -a[0] * 1.0e-6, tmin = a[1] * 1.0e-6, tb = -a[2] * 1.0e-6;
    g_tb_all = tb;
    if(g_tree_build_is_warm && tb > 0.0 && g_warm_sample_gen != g_last_tree_gen) {
        g_tb_warm = g_tb_warm > 0.0 ? 0.75 * g_tb_warm + 0.25 * tb : tb;
        ++g_warm_samples;
        g_warm_sample_gen = g_last_tree_gen;
    }
    g_B_all = (a[3] > 0) ? -1.0 : -a[3] * 1.0e-6;
    g_b_dirty = 0;
    /* Do not mix unmapped discoveries (e.g. after a failed stale refresh cleared g_valid) into mapped savings. */
    if(!g_map_this_tree || g_valid) {g_E_tree += DMAX(tmax - tmin, 0.0); g_n_tree++;}
    if(a[SOURCE_REACH_GATE_STOPPED] < 0) {
        g_cur_censored = 1;
        if(a[SOURCE_REACH_GATE_STOPPED] <= -2) {
            /* A stopped probe can build a map on this very tree, bypassing
             * the unmapped close path. Preserve the censored baseline there
             * and increase backoff only when another probe actually fails. */
            if(!g_cur_vol_censored) {
                g_vol_censored_release_backoff = g_vol_censored_release_backoff == 0
                    ? srm_release_initial()
                    : std::min(srm_release_max(), 2 * g_vol_censored_release_backoff);
            }
            g_cur_vol_censored = 1;
            g_off_vol_censored = 1;
            g_vol_censored_nogain_trees = 0;
        }
    }
    if(a[SOURCE_REACH_GATE_STOPPED] < 0 && !g_wanted && !g_map_this_tree) {
        g_wanted = 1;
        if(ThisTask == 0) {
            printf("source-reach map: on (%s)\n",
                   (a[SOURCE_REACH_GATE_STOPPED] <= -2)
                       ? "cold envelope flood stopped before Alltoallv"
                       : "cold receiver walk stopped after the map's cost");
            fflush(stdout);
        }
    }
    if(g_wanted || g_map_this_tree) {return;}
    /* the map's measured cost per tree, or before it was ever built the tree build it is part of */
    const double cost = (g_B_all >= 0) ? g_B_all : tb;
    if(g_E_tree > cost && g_E_tree > g_E_nogain) {
        g_wanted = 1;
        if(ThisTask == 0) {printf("source-reach map: on (corridor imbalance %g s this tree > cost %g s)\n", g_E_tree, cost); fflush(stdout);}
    }
}

/* Entered collectively after a successful symmetric discovery. The ordinary
 * imbalance/probe vote above also runs on unsuccessful calls. */
void source_reach_map_measure_decay(const long long *a, const char *caller,
                                    unsigned int radius_policy, unsigned int supply_mask,
                                    double reach_scale, long long local_queries,
                                    long long max_sent, long long max_received,
                                    long long known_global_queries)
{
    if(!g_map_this_tree || !g_valid) {return;}
    constexpr long long min_queries = 4096;
    const long long min_activity = (All.TotNumPart + 399) / 400;
    if(GlobNumForceUpdate < min_activity ||
       -a[5] * NTask < std::max(min_queries, min_activity)) {return;}

    long long global_queries = known_global_queries;
    if(global_queries < 0) {
        MPI_Allreduce(&local_queries, &global_queries, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    }
    if(global_queries < std::max(min_queries, min_activity) || !caller) {return;}

    /* The caller name, policy, and reach scale are collective inputs. A fixed
     * 16-entry associative table keeps up to 16 distinct qualifying
     * (caller, radius_policy, supply_mask, reach_scale) histories independent
     * per tree without allocating or aliasing distinct scales (e.g. 1.0 vs 1.25),
     * with deterministic rank-uniform LRU eviction if capacity is exceeded. */
    uint64_t caller_hash = 14695981039346656037ULL;
    for(const unsigned char *c = reinterpret_cast<const unsigned char *>(caller); *c; ++c) {
        caller_hash = (caller_hash ^ *c) * 1099511628211ULL;
    }
    int slot = -1;
    int empty_slot = -1;
    int lru_slot = 0;
    for(int s = 0; s < SRM_DECAY_SLOTS; ++s) {
        const auto &e = g_decay_samples[s];
        if(e.workload[0] <= 0) {
            if(empty_slot < 0) {empty_slot = s;}
            continue;
        }
        if(e.caller == caller_hash && e.radius_policy == radius_policy
           && e.supply_mask == supply_mask && e.reach_scale == reach_scale) {
            slot = s;
            break;
        }
        if(g_decay_samples[lru_slot].workload[0] <= 0
           || e.last_used_seq < g_decay_samples[lru_slot].last_used_seq) {
            lru_slot = s;
        }
    }
    const uint64_t use_seq = ++g_decay_use_seq;
    const SrmDecaySample current{caller_hash, radius_policy, supply_mask, reach_scale,
                                 {global_queries, -a[5], max_sent, max_received}, -a[0] * 1.e-6, 0, use_seq};
    if(slot < 0) {
        const int dst = (empty_slot >= 0) ? empty_slot : lru_slot;
        g_decay_samples[dst] = current;
        return;
    }
    auto &sample = g_decay_samples[slot];
    sample.last_used_seq = use_seq;
    if(All.Ti_Current == g_build_ti) {
        /* Refresh baseline on same-timestamp fresh-tree calls (never charge decay on a fresh tree). */
        if(global_queries >= sample.workload[0]) {sample = current;}
        return;
    }

    /* Scale fresh discovery time linearly by global query count (with a 20 ms
     * fixed launch/collective floor and 25% headroom). Ignore sub-50 ms calls
     * so small-step jitter never accumulates spurious rebuild debt. */
    const double fixed = std::min(sample.fresh_time, 0.02);
    const double scale = (double)global_queries / (double)sample.workload[0];
    const double allowed = 1.25 * (fixed + std::max(sample.fresh_time - fixed, 0.0) * scale);
    if(current.fresh_time > 0.05 && current.fresh_time > allowed) {
        sample.debt += current.fresh_time - allowed;
    } else if(current.fresh_time < allowed) {
        sample.debt = std::max(sample.debt - 0.5 * (allowed - current.fresh_time), 0.0);
    }
    /* The startup timing includes one-time allocation and is a poor predictor
     * of replacing the first long-lived tree. Price that replacement with a
     * startup ceiling until steady-state build timings are available. */
    double tree_cost = std::min(g_tb_all, 0.35);
    if(g_tree_build_is_warm) {
        tree_cost = g_warm_samples >= 2 ? std::max(g_tb_all, g_tb_warm) : g_tb_all;
    } else if(g_warm_samples >= 2) {
        tree_cost = g_tb_warm;
    }
    const double rebuild_cost = tree_cost + std::max(g_B_all, 0.0);
    const bool rapid_decay = (current.fresh_time > 0.10 && current.fresh_time > 3.0 * allowed &&
                              sample.debt > 0.5 * rebuild_cost);
    if(sample.debt > rebuild_cost || rapid_decay) {
        TreeReconstructFlag = 1;
        if(ThisTask == 0) {
            printf("source-reach map: tree rebuild requested (%s, debt %g s, tree + map build %g s)\n",
                   rapid_decay ? "rapid map decay" : "map decay", sample.debt, rebuild_cost);
            fflush(stdout);
        }
        sample.debt = 0;
    }
}

void source_reach_map_prepare(void)
{
    if(!g_valid || g_now_ti == All.Ti_Current) {return;}
    g_now_drift = (All.Ti_Current > g_build_ti) ? get_drift_factor_undilated(g_build_ti, All.Ti_Current) : 0.0;
    g_now_ti = All.Ti_Current;
}

int source_reach_map_query_leaf(const double pos[3])
{
    if(!g_valid) {return -1;}
    const int leaf = domain_topleaf_of_position(pos);
    if(leaf < 0 || leaf >= NTopleaves || DomainTask[leaf] != ThisTask) {return -1;}
    const int slot = own_slot(leaf);
    if(slot < 0) {return -1;}
    /* the lists were tested against the cube at the build; the key clamps a position outside the extent to a boundary
       leaf, so the position is checked against that cube */
    const int leaf_node = DomainNodeIndex[leaf];
    const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready();
    const int off = hv ? leaf_node - hv->tree_base : -1;
    double cx, cy, cz;
    if(hv && hv->nodes && off >= 0 && off < hv->num_nodes) {
        cx = hv->nodes[off].center[0]; cy = hv->nodes[off].center[1]; cz = hv->nodes[off].center[2];
    } else {
        /* The walk's caller leased the node arrays before its threaded region (mode_b_host_tree_ensure_for_host_fallback):
         * O(1) here; an unwritten tree is never read (no map leaf on a failed lease). */
        if(!gpu_gravity_tree_ensure_host_aos("source_reach_map_query_leaf")) {return -1;}
        const struct NODE *nop = &Nodes[leaf_node];
        cx = (double) nop->center[0]; cy = (double) nop->center[1]; cz = (double) nop->center[2];
    }
    const double hw = (double) g_own[slot].half_len;
    double s[3];
    map_separation(cx - pos[0], cy - pos[1], cz - pos[2], hw, &s[0], &s[1], &s[2]);
    if(!(s[0] <= hw && s[1] <= hw && s[2] <= hw)) {return -1;}
    return slot;
}

int source_reach_map_verdict(int query_leaf, int leaf, int leaf_node, const double pos[3], double h_q,
                             unsigned int type_mask, double j_reach_scale)
{
    if(!g_valid || g_now_ti != All.Ti_Current || query_leaf < 0 || leaf < 0 || leaf >= NTopleaves) {return -1;}
    if(!(j_reach_scale <= g_scale_max) || g_stale[leaf]) {return -1;}
    const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready();
    double center[3], hn, vmax_l, divvmax_l;
    if(hv && hv->nodes && (leaf_node - hv->tree_base) >= 0 && (leaf_node - hv->tree_base) < hv->num_nodes) {
        const ModeBHostNode &hnode = hv->nodes[leaf_node - hv->tree_base];
        center[0] = hnode.center[0]; center[1] = hnode.center[1]; center[2] = hnode.center[2];
        hn = 0.5 * hnode.len;
        vmax_l = hnode.vmax;
        divvmax_l = hnode.divVmax;
    } else {
        if(!gpu_gravity_tree_ensure_host_aos("source_reach_map_verdict")) {return -1;}   /* O(1): leased before the walk's region */
        const struct NODE *nop = &Nodes[leaf_node];
        center[0] = (double) nop->center[0]; center[1] = (double) nop->center[1]; center[2] = (double) nop->center[2];
        hn = 0.5 * (double) nop->len;
        vmax_l = (double) Extnodes[leaf_node].vmax;
        divvmax_l = (double) Extnodes[leaf_node].divVmax;
    }
    /* r < h_q: the query's own radius against the leaf's box */
    if(map_overlap(center[0] - pos[0], center[1] - pos[1], center[2] - pos[2], hn, hn, hn, h_q)) {return 1;}
    /* r < s h_j: only while the leaf has moved and grown no more than its lists allowed for */
    const double widen = TREE_NODE_WIDENING_DELTA(vmax_l, g_now_drift);
    const double growth = divvmax_l * g_now_drift;
    if(!(widen <= (double) g_widen_allowed[leaf]) || !(growth <= (double) g_growth_allowed[leaf])) {return -1;}
    const OwnLeaf &own = g_own[query_leaf];
    if(!srm_ensure_host_recv()) {return -1;}
    const SourceReachEntry *e = find_entry(g_recv, own.recv_first, own.recv_end, own.leaf, leaf, 1);
    if(!e) {return 0;}
    return source_reach_entry_overlaps(*e, center, widen, growth, pos, type_mask, j_reach_scale);
}

template <typename Bounds>
static bool source_reach_build_clusters(std::vector<SourceReachFallbackCluster> &clusters, int n, Bounds bounds)
{
    const int fanout = SOURCE_REACH_FB_CLUSTER_FANOUT;
    clusters.reserve((n + fanout - 1) / fanout);
    for(int first = 0; first < n; first += fanout) {
        SourceReachFallbackCluster c;
        c.first = first;
        c.count = std::min(fanout, n - first);
        for(int d = 0; d < 3; d++) {
            double lo, hi;
            bounds(first, d, lo, hi);
            if(!std::isfinite(lo) || !std::isfinite(hi)) {return false;}
            for(int k = first + 1; k < first + c.count; k++) {
                double child_lo, child_hi;
                bounds(k, d, child_lo, child_hi);
                if(!std::isfinite(child_lo) || !std::isfinite(child_hi)) {return false;}
                lo = DMIN(lo, child_lo);
                hi = DMAX(hi, child_hi);
            }
            c.center[d] = 0.5 * (lo + hi);
            const double half = DMAX(c.center[d] - lo, hi - c.center[d]);
            c.half_ext[d] = half + 1.e-12 * (fabs(c.center[d]) + half);
            if(!std::isfinite(c.center[d]) || !std::isfinite(c.half_ext[d])) {return false;}
        }
        clusters.push_back(c);
    }
    return true;
}

/* Coverage certificate for split prep, including unordered bounds. */
KOKKOS_INLINE_FUNCTION
static bool srm_coverage_failed(unsigned char stale, double widen, double growth,
                                float widen_allowed, float growth_allowed)
{
    return stale || !(widen <= (double)widen_allowed) || !(growth <= (double)growth_allowed);
}

KOKKOS_INLINE_FUNCTION
static bool srm_preflight_decayed(unsigned char stale, double widen, double growth,
                                 float widen_allowed, float growth_allowed)
{
    return stale != 2 && (stale == 1 || widen > widen_allowed || growth > growth_allowed);
}

static int srm_count_decayed_leaves(double drift)
{
    const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready();
    const bool aos_stale = gpu_gravity_tree_host_aos_stale();
    if(aos_stale) {
        ForcePublishedGpuTree tree{};
        if(force_tree_published_gpu_view(tree) && tree.nodes && tree.local_nodes >= NTopnodes && NTopleaves > 0) {
            try {
                using Exec = Kokkos::DefaultExecutionSpace;
                Exec exec;
                const uint64_t se = __atomic_load_n(&g_stale_epoch, __ATOMIC_ACQUIRE);
                const long tg = force_treebuild_generation();
                auto &c = g_srm_preflight_cache;
                const bool cache_hit = c.valid && c.d_leaves != nullptr && c.d_failed != nullptr
                    && c.build_gen == g_build_gen && c.stale_epoch == se
                    && c.tree_gen == tg && c.node_base == tree.node_base && c.n_topleaves == NTopleaves;
                if(!cache_hit) {
                    const size_t need_bytes = (size_t) NTopleaves * sizeof(SrmPreflightLeaf);
                    const size_t grow_bytes = (c.d_leaves && c.cap >= NTopleaves ? 0 : need_bytes)
                        + (c.d_failed ? 0 : sizeof(int));
                    if(grow_bytes > 0 && !gizmo_gpu_let_hbm_fits(grow_bytes)) {
                        c.release();
                        goto host_fallback;
                    }
                    std::vector<SrmPreflightLeaf> leaves((size_t) NTopleaves);
                    for(int t = 0; t < NTopleaves; ++t) {
                        const int node = DomainNodeIndex[t] - tree.node_base;
                        if(node < 0 || node >= NTopnodes) {return -1;}
                        leaves[(size_t) t] = {node, g_widen_allowed[(size_t) t], g_growth_allowed[(size_t) t], g_stale[(size_t) t]};
                    }
                    if(!c.d_leaves || c.cap < NTopleaves) {
                        if(c.d_leaves) {gizmo_gpu_free_device(c.d_leaves); c.d_leaves = nullptr; c.cap = 0;}
                        c.d_leaves = static_cast<SrmPreflightLeaf *>(gizmo_gpu_alloc_device(need_bytes, "srm_preflight_leaves"));
                        if(!c.d_leaves) {c.release(); goto host_fallback;}
                        c.cap = NTopleaves;
                    }
                    if(!c.d_failed) {
                        c.d_failed = static_cast<int *>(gizmo_gpu_alloc_device(sizeof(int), "srm_preflight_failed"));
                        if(!c.d_failed) {c.release(); goto host_fallback;}
                    }
                    if(!c.h_failed) {
                        c.h_failed = static_cast<int *>(gizmo_gpu_alloc_pinned_host(sizeof(int), "srm_preflight_failed_pin"));
                    }
                    Kokkos::deep_copy(exec, SrmDeviceView<SrmPreflightLeaf>(c.d_leaves, NTopleaves),
                                      SrmHostView<const SrmPreflightLeaf>(leaves.data(), NTopleaves));
                    exec.fence("srm_preflight_upload");
                    c.build_gen = g_build_gen;
                    c.stale_epoch = se;
                    c.tree_gen = tg;
                    c.node_base = tree.node_base;
                    c.n_topleaves = NTopleaves;
                    c.valid = true;
                }
                const SrmPreflightLeaf *d_in = c.d_leaves;
                const auto vmax = tree.nodes->vmax, divvmax = tree.nodes->divVmax;
                Kokkos::View<int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d_res(c.d_failed);
                Kokkos::parallel_reduce("srm_preflight_decay", Kokkos::RangePolicy<Exec>(exec, 0, NTopleaves),
                    KOKKOS_LAMBDA(int t, int &sum) {
                        const auto leaf = d_in[t];
                        sum += srm_preflight_decayed(leaf.stale, TREE_NODE_WIDENING_DELTA(vmax[leaf.node], drift),
                                                   (double)divvmax[leaf.node] * drift,
                                                   leaf.widen_allowed, leaf.growth_allowed);
                    }, d_res);
                if(c.h_failed) {
                    Kokkos::View<int, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_res(c.h_failed);
                    Kokkos::deep_copy(exec, h_res, d_res);
                    exec.fence("srm_preflight_decay");
                    if(gizmo_gpu_check_last_error("srm_preflight_decay", NTopleaves) != 0) {c.release(); return -1;}
                    return *c.h_failed;
                }
                exec.fence("srm_preflight_decay");
                if(gizmo_gpu_check_last_error("srm_preflight_decay", NTopleaves) != 0) {c.release(); return -1;}
                int failed = 0;
                if(!gizmo_gpu_copy_from_device_staged(&failed, c.d_failed, sizeof(int))) {c.release(); return -1;}
                return failed;
            } catch(...) {
                try {Kokkos::fence("srm_preflight_recover");} catch(...) {
                    gizmo_fatal_fast_exit(90009201, "SRM preflight recovery fence failed");
                }
                (void) gizmo_gpu_check_last_error("srm_preflight_recover", NTopleaves, -1, false);
                g_srm_preflight_cache.release();
                return -1;
            }
        }
    }
host_fallback:
    if(!hv && (aos_stale || !Extnodes)) {return -1;}
    int failed = 0;
    for(int t = 0; t < NTopleaves; ++t) {
        const int node = DomainNodeIndex[t];
        double vmax, divvmax;
        if(hv && node >= hv->tree_base && node - hv->tree_base < hv->num_nodes) {
            const auto &leaf = hv->nodes[node - hv->tree_base];
            vmax = leaf.vmax;
            divvmax = leaf.divVmax;
        } else {
            if(aos_stale || !Extnodes) {return -1;}
            vmax = Extnodes[node].vmax;
            divvmax = Extnodes[node].divVmax;
        }
        failed += srm_preflight_decayed(g_stale[t], TREE_NODE_WIDENING_DELTA(vmax, drift), divvmax * drift,
                                      g_widen_allowed[t], g_growth_allowed[t]);
    }
    return failed;
}

void source_reach_map_preflight_decay()
{
    constexpr int min_failed = 4096;
    const long long min_activity = std::max(4096LL, (All.TotNumPart + 399) / 400);
    if(!g_valid || !g_map_this_tree || TreeReconstructFlag || All.Ti_Current <= g_build_ti ||
       GlobNumForceUpdate < min_activity || NTopleaves < min_failed) {return;}

    const double drift = get_drift_factor_undilated(g_build_ti, All.Ti_Current);
    const int local = srm_count_decayed_leaves(drift);
    int failed = local;
    if(NTask > 1) {MPI_Allreduce(&local, &failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);}
    /* Isolated failures already use conservative node bounds. Preempt discovery
     * only for broad decay, on the scale of the split sender's fallback budget. */
    if(failed >= min_failed && 10LL * failed >= NTopleaves) {
        TreeReconstructFlag = 1;
        if(ThisTask == 0) {
            printf("source-reach map: preflight tree rebuild requested (%d/%d leaves decayed, drift %.6g, lifetime %.6g)\n",
                   failed, NTopleaves, drift, g_lifetime_drift);
            fflush(stdout);
        }
    }
}

void source_reach_map_build_split_prep(SourceReachSplitPrep &prep, unsigned int type_mask, double j_reach_scale)
{
    prep.valid = 0;
    prep.fallback_leaves.clear();
    prep.fb_l1.clear();
    prep.fb_l2.clear();
    source_reach_map_prepare();
    if(!g_valid || g_now_ti != All.Ti_Current || !(j_reach_scale <= g_scale_max) || NTopleaves <= 0) {return;}
    if((int) g_stale.size() < NTopleaves || (int) g_widen_allowed.size() < NTopleaves || (int) g_growth_allowed.size() < NTopleaves) {return;}
    try {
        prep.remote.resize((size_t) NTopleaves);
    } catch(const std::bad_alloc &) {
        prep.remote.clear();
        return;
    }
    prep.type_mask = type_mask;
    prep.j_reach_scale = j_reach_scale;
    const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready();
    std::vector<ModeBHostNode> top_nodes;
    ModeBHostTreeView top_view{};
    /* The GPU sender only needs the replicated top tree for split prep.
     * Keep the local subtrees and links out of the host snapshot. */
    if(!hv && gpu_gravity_tree_host_aos_stale()) {
        try {
            top_nodes.resize(NTopnodes);
            if(gpu_mode_b_pack_top_nodes(top_nodes.data(), NTopnodes) == 0) {
                top_view.nodes = top_nodes.data();
                top_view.tree_base = All.TreeNodeIndexBase;
                top_view.num_nodes = NTopnodes;
                hv = &top_view;
            }
        } catch(const std::bad_alloc &) {}
    }
    /* Split prep can read a compact snapshot or current host nodes. */
    if(!hv && (gpu_gravity_tree_host_aos_stale() || !Nodes || !Extnodes)) {return;}
    const integertime ti_now = All.Ti_Current;
    /* Single-source-of-truth per-leaf read-only bound prediction and fallback eligibility predicate. */
    auto eval_leaf = [&](int leaf, integertime &last_ti, double &last_dt_widen) -> bool {
        SourceReachRemoteLeafPrep &rp = prep.remote[(size_t) leaf];
        if(DomainTask[leaf] == ThisTask) {
            rp.node_h = 0.0;
            rp.fallback = 0;
            return false;
        }
        const int leaf_node = DomainNodeIndex[leaf];
        double leaf_len = 0.0, leaf_vmax = 0.0, leaf_divvmax = 0.0;
        mode_b_predict_topleaf_bounds(leaf_node, hv, ti_now, type_mask, j_reach_scale,
                                      &last_ti, &last_dt_widen,
                                      rp.center, &leaf_len, &rp.node_h, &leaf_vmax, &leaf_divvmax);
        rp.half_len = 0.5 * leaf_len;
        rp.widen = TREE_NODE_WIDENING_DELTA(leaf_vmax, g_now_drift);
        rp.growth = leaf_divvmax * g_now_drift;
        const bool fb = srm_coverage_failed(g_stale[leaf], rp.widen, rp.growth,
                                            g_widen_allowed[leaf], g_growth_allowed[leaf]);
        rp.fallback = fb;
        return fb && rp.node_h > 0.0;
    };
    try {
#ifdef _OPENMP
        const int threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) NTopleaves);
        const int nblk = threaded ? std::min(128, omp_get_max_threads()) : 1;
        if(nblk > 1) {
            std::atomic<long long> fb_total(0);
            std::vector<std::vector<int>> blk_fb((size_t) nblk);
            #pragma omp parallel for schedule(static, 1) num_threads(nblk)
            for(int blk = 0; blk < nblk; blk++) {
                const int lo = (int)((long long) NTopleaves * blk / nblk);
                const int hi = (int)((long long) NTopleaves * (blk + 1) / nblk);
                integertime last_ti = -1;
                double last_dt_widen = 0.0;
                try {
                    for(int leaf = lo; leaf < hi; leaf++) {
                        if(fb_total.load(std::memory_order_relaxed) > SOURCE_REACH_SPLIT_MAX_FALLBACK) {break;}
                        if(eval_leaf(leaf, last_ti, last_dt_widen)) {
                            const long long tot = fb_total.fetch_add(1, std::memory_order_relaxed) + 1;
                            if(tot > SOURCE_REACH_SPLIT_MAX_FALLBACK) {break;}
                            blk_fb[blk].push_back(leaf);
                        }
                    }
                } catch(const std::bad_alloc &) {
                    /* Exceptions must stay inside the OpenMP block. Use the cap's stop signal. */
                    fb_total.store(SOURCE_REACH_SPLIT_MAX_FALLBACK + 1, std::memory_order_relaxed);
                }
            }
            const long long final_fb = fb_total.load(std::memory_order_relaxed);
            if(final_fb > SOURCE_REACH_SPLIT_MAX_FALLBACK) {
                prep.remote.clear();
                return;
            }
            prep.fallback_leaves.reserve((size_t) final_fb);
            for(const auto &leaves : blk_fb) {
                prep.fallback_leaves.insert(prep.fallback_leaves.end(), leaves.begin(), leaves.end());
            }
        } else
#endif
        {
            integertime last_ti = -1;
            double last_dt_widen = 0.0;
            for(int leaf = 0; leaf < NTopleaves; leaf++) {
                if(eval_leaf(leaf, last_ti, last_dt_widen)) {
                    if((long long) prep.fallback_leaves.size() >= SOURCE_REACH_SPLIT_MAX_FALLBACK) {
                        prep.remote.clear();
                        prep.fallback_leaves.clear();
                        return;
                    }
                    prep.fallback_leaves.push_back(leaf);
                }
            }
        }
        if((long long) prep.fallback_leaves.size() > SOURCE_REACH_FB_CLUSTER_FANOUT) {
            /* Preserve Peano order and bound each child's expanded box. Nearest-image
             * overlap with the parent is conservative on both periodic and open axes. */
            const bool bounded =
                source_reach_build_clusters(prep.fb_l1, (int) prep.fallback_leaves.size(),
                    [&](int k, int d, double &lo, double &hi) {
                        const auto &rp = prep.remote[prep.fallback_leaves[k]];
                        const double extent = rp.half_len + rp.node_h;
                        lo = rp.center[d] - extent;
                        hi = rp.center[d] + extent;
                    }) &&
                source_reach_build_clusters(prep.fb_l2, (int) prep.fb_l1.size(),
                    [&](int k, int d, double &lo, double &hi) {
                        const auto &c = prep.fb_l1[k];
                        lo = c.center[d] - c.half_ext[d];
                        hi = c.center[d] + c.half_ext[d];
                    });
            if(!bounded) {
                prep.remote.clear();
                prep.fallback_leaves.clear();
                prep.fb_l1.clear();
                prep.fb_l2.clear();
                return;
            }
        }
    } catch(const std::bad_alloc &) {
        prep.remote.clear();
        prep.fallback_leaves.clear();
        prep.fb_l1.clear();
        prep.fb_l2.clear();
        return;
    }
    prep.valid = 1;
}

int source_reach_map_split_prep_is_cached(unsigned int type_mask, double j_reach_scale)
{
    if(!g_valid || !g_split_prep_cache.valid) {return 0;}
    return (g_split_prep_cache.build_gen == g_build_gen &&
            g_split_prep_cache.stale_epoch == __atomic_load_n(&g_stale_epoch, __ATOMIC_ACQUIRE) &&
            g_split_prep_cache.bound_epoch == mode_b_tree_bound_epoch() &&
            g_split_prep_cache.ti_now == All.Ti_Current &&
            g_split_prep_cache.type_mask == type_mask &&
            g_split_prep_cache.j_reach_scale == j_reach_scale) ? 1 : 0;
}

const SourceReachSplitPrep &source_reach_map_get_split_prep(unsigned int type_mask, double j_reach_scale)
{
    const uint64_t se = __atomic_load_n(&g_stale_epoch, __ATOMIC_ACQUIRE);
    const uint64_t be = mode_b_tree_bound_epoch();
    if(g_valid && g_split_prep_cache.valid &&
       g_split_prep_cache.build_gen == g_build_gen &&
       g_split_prep_cache.stale_epoch == se &&
       g_split_prep_cache.bound_epoch == be &&
       g_split_prep_cache.ti_now == All.Ti_Current &&
       g_split_prep_cache.type_mask == type_mask &&
       g_split_prep_cache.j_reach_scale == j_reach_scale)
    {
        return g_split_prep_cache.prep;
    }
    source_reach_map_build_split_prep(g_split_prep_cache.prep, type_mask, j_reach_scale);
    g_split_prep_cache.build_gen     = g_build_gen;
    g_split_prep_cache.stale_epoch   = __atomic_load_n(&g_stale_epoch, __ATOMIC_ACQUIRE);
    g_split_prep_cache.bound_epoch   = mode_b_tree_bound_epoch();
    g_split_prep_cache.ti_now        = All.Ti_Current;
    g_split_prep_cache.type_mask     = type_mask;
    g_split_prep_cache.j_reach_scale = j_reach_scale;
    g_split_prep_cache.valid         = g_split_prep_cache.prep.valid;
    return g_split_prep_cache.prep;
}

bool srm_device_recv_view(SourceReachDeviceRecvView &out)
{
    out = {};
    if(!g_valid || !g_device_receive.offsets) {return false;}
    out = {g_device_receive.entries, g_device_receive.offsets, g_device_receive.count,
           (int) g_own.size(), g_build_gen};
    return true;
}

int source_reach_map_get_device_snapshot(SourceReachDeviceSnapshot *out,
                                         unsigned int type_mask,
                                         double j_reach_scale)
{
    if(!out || !g_valid || g_top_walk.empty() || g_own.empty() || NTopleaves <= 0) {return 0;}
    source_reach_map_prepare();
    if(!source_reach_map_split_prep_is_cached(type_mask, j_reach_scale)) {return 0;}
    const SourceReachSplitPrep &prep = source_reach_map_get_split_prep(type_mask, j_reach_scale);
    if(!prep.valid || (int) prep.remote.size() != NTopleaves) {return 0;}
    out->top_walk = reinterpret_cast<const SourceReachDeviceSnapshot::TopWalkNode *>(g_top_walk.data());
    out->n_top_walk = (int) g_top_walk.size();
    out->own = reinterpret_cast<const SourceReachDeviceSnapshot::OwnLeaf *>(g_own.data());
    out->n_own = (int) g_own.size();
    out->leaf_to_own_slot = g_leaf_to_own_slot.data();
    out->n_leaf_to_own_slot = (int) g_leaf_to_own_slot.size();
    SourceReachDeviceRecvView device_recv{};
    out->recv_on_device = srm_device_recv_view(device_recv);
    out->recv = out->recv_on_device ? device_recv.entries : g_recv.data();
    out->n_recv = out->recv_on_device ? device_recv.n_entries : (int64_t)g_recv.size();
    out->remote = prep.remote.data();
    out->fallback_leaves = prep.fallback_leaves.empty() ? nullptr : prep.fallback_leaves.data();
    out->fallback_count = (int) prep.fallback_leaves.size();
    out->fb_l1 = prep.fb_l1.data();
    out->n_fb_l1 = (int) prep.fb_l1.size();
    out->fb_l2 = prep.fb_l2.data();
    out->n_fb_l2 = (int) prep.fb_l2.size();
    out->widen_allowed = g_widen_allowed.data();
    out->growth_allowed = g_growth_allowed.data();
    out->stale = g_stale.data();
    out->n_remote = NTopleaves;
    out->build_gen = g_build_gen;
    out->stale_epoch = __atomic_load_n(&g_stale_epoch, __ATOMIC_ACQUIRE);
    out->bound_epoch = mode_b_tree_bound_epoch();
    out->ti_now = All.Ti_Current;
    out->type_mask = type_mask;
    out->j_reach_scale = j_reach_scale;
    return 1;
}

int source_reach_map_is_active(void)
{
    return g_valid ? 1 : 0;
}

int source_reach_map_is_valid_for_gpu_sender(unsigned int type_mask,
                                             double j_reach_scale)
{
    (void)type_mask;
    if(!g_valid || g_top_walk.empty() || g_own.empty() || NTopleaves <= 0) {return 0;}
    source_reach_map_prepare();
    if(!g_valid || g_now_ti != All.Ti_Current || !(j_reach_scale <= g_scale_max)) {return 0;}
    if((int) g_stale.size() < NTopleaves || (int) g_widen_allowed.size() < NTopleaves ||
       (int) g_growth_allowed.size() < NTopleaves) {return 0;}
    return 1;
}

int source_reach_map_get_device_raw_snapshot(SourceReachDeviceSnapshot *out,
                                             unsigned int type_mask,
                                             double j_reach_scale,
                                             double *now_drift_out)
{
    if(!out || !source_reach_map_is_valid_for_gpu_sender(type_mask, j_reach_scale)) {return 0;}
    out->top_walk = reinterpret_cast<const SourceReachDeviceSnapshot::TopWalkNode *>(g_top_walk.data());
    out->n_top_walk = (int) g_top_walk.size();
    out->own = reinterpret_cast<const SourceReachDeviceSnapshot::OwnLeaf *>(g_own.data());
    out->n_own = (int) g_own.size();
    out->leaf_to_own_slot = g_leaf_to_own_slot.data();
    out->n_leaf_to_own_slot = (int) g_leaf_to_own_slot.size();
    SourceReachDeviceRecvView device_recv{};
    out->recv_on_device = srm_device_recv_view(device_recv);
    out->recv = out->recv_on_device ? device_recv.entries : g_recv.data();
    out->n_recv = out->recv_on_device ? device_recv.n_entries : (int64_t)g_recv.size();
    out->remote = nullptr;
    out->fallback_leaves = nullptr;
    out->fallback_count = 0;
    out->fb_l1 = nullptr;
    out->n_fb_l1 = 0;
    out->fb_l2 = nullptr;
    out->n_fb_l2 = 0;
    out->widen_allowed = g_widen_allowed.data();
    out->growth_allowed = g_growth_allowed.data();
    out->stale = g_stale.data();
    out->n_remote = NTopleaves;
    out->build_gen = g_build_gen;
    out->stale_epoch = __atomic_load_n(&g_stale_epoch, __ATOMIC_ACQUIRE);
    out->bound_epoch = mode_b_tree_bound_epoch();
    out->ti_now = All.Ti_Current;
    out->type_mask = type_mask;
    out->j_reach_scale = j_reach_scale;
    if(now_drift_out) {*now_drift_out = g_now_drift;}
    return 1;
}

long long source_reach_map_own_recv_count(int query_leaf)
{
    if(query_leaf < 0 || query_leaf >= (int) g_own.size()) {return 0;}
    const OwnLeaf &own = g_own[(size_t) query_leaf];
    return own.recv_end - own.recv_first;
}

double source_reach_map_root_build_half_len(void)
{
    return g_valid && !g_top_walk.empty() ? g_top_walk.front().half_len : 0.0;
}

bool source_reach_map_own_leaf_has_active_recv(int leaf, const SourceReachSplitPrep &prep)
{
    const int slot = own_slot(leaf);
    if(!source_reach_map_tests_members() || !prep.valid || slot < 0 || slot >= (int)g_own.size()) {return true;}
    const OwnLeaf &own = g_own[(size_t)slot];
    const long long linear_work = own.recv_end - own.recv_first
        + (prep.fb_l2.empty() ? (long long)prep.fallback_leaves.size() : 0LL);
    if(linear_work > SOURCE_REACH_SPLIT_MAX_LINEAR_WORK) {return true;}
    /* An occupied device row passes this host prefilter. The sender evaluates
     * its exact entry predicates in HBM. An empty row needs no payload. */
    if(g_device_receive.offsets) {return own.recv_first != own.recv_end;}
    for(long long idx = own.recv_first; idx < own.recv_end; idx++) {
        const SourceReachEntry &e = g_recv[(size_t)idx];
        if(e.t_leaf < 0 || e.t_leaf >= (int)prep.remote.size()) {return true;}
        const SourceReachRemoteLeafPrep &rp = prep.remote[(size_t)e.t_leaf];
        if(rp.fallback || !(rp.node_h > 0.0)) {continue;}
        for(int t = 0; t < 6; t++) {
            if((prep.type_mask & (1u << t)) && e.reach[t] >= 0.0) {return true;}
        }
    }
    return false;
}

double source_reach_map_own_leaf_filter_half_len(int leaf, const double center[3])
{
    const int slot = own_slot(leaf);
    if(slot < 0 || slot >= (int)g_own.size()) {return 0.0;}
    const int off = DomainNodeIndex[leaf] - All.TreeNodeIndexBase;
    if(off < 0 || off >= (int)g_top_walk.size()) {return 0.0;}
    const TopTreeWalkNode &build = g_top_walk[(size_t)off];
    for(int ax = 0; ax < 3; ax++) {
        if(center[ax] != build.center[ax]) {return 0.0;}
    }
    /* The Peano position lookup can clamp at the domain edges, and rounded tree
     * centers and widths need not reproduce the key boundaries exactly. Certify
     * an inset cube by checking all its corners against the canonical leaf lookup. */
    const double half = (double)g_own[(size_t)slot].half_len;
    const double scale = DMAX(half, DMAX(fabs(center[0]), DMAX(fabs(center[1]), fabs(center[2]))));
    const double inner = half - DMAX(1.e-9, 8.0 * std::numeric_limits<MyFloat>::epsilon()) * scale;
    if(!(inner > 0.0) || !std::isfinite(inner)) {return 0.0;}
    for(int corner = 0; corner < 8; corner++) {
        double pos[3];
        for(int ax = 0; ax < 3; ax++) {pos[ax] = center[ax] + ((corner & (1 << ax)) ? inner : -inner);}
        if(domain_topleaf_of_position(pos) != leaf) {return 0.0;}
    }
    return inner;
}

void source_reach_map_collect_j_side(const SourceReachSplitPrep &prep, int query_leaf, const double pos[3],
                                     std::vector<int> &out_leaves)
{
    if(!prep.valid || query_leaf < 0 || query_leaf >= (int) g_own.size()) {return;}
    if(!srm_ensure_host_recv()) {
        for(int leaf = 0; leaf < (int) prep.remote.size(); ++leaf) {
            const auto &rp = prep.remote[(size_t) leaf];
            if(rp.node_h > 0.0 && map_overlap(rp.center[0] - pos[0], rp.center[1] - pos[1],
                                              rp.center[2] - pos[2], rp.half_len, rp.half_len,
                                              rp.half_len, rp.node_h)) {out_leaves.push_back(leaf);}
        }
        return;
    }
    const OwnLeaf &own = g_own[(size_t) query_leaf];
    for(long long idx = own.recv_first; idx < own.recv_end; idx++) {
        const SourceReachEntry &e = g_recv[(size_t) idx];
        const int leaf = e.t_leaf;
        const SourceReachRemoteLeafPrep &rp = prep.remote[(size_t) leaf];
        if(rp.fallback || !(rp.node_h > 0.0)) {continue;}
        const int hit = source_reach_entry_overlaps(e, rp.center, rp.widen, rp.growth, pos,
                                                    prep.type_mask, prep.j_reach_scale);
        if(hit == 0) {continue;}
        if(map_overlap(rp.center[0] - pos[0], rp.center[1] - pos[1], rp.center[2] - pos[2],
                       rp.half_len, rp.half_len, rp.half_len, rp.node_h)) {
            out_leaves.push_back(leaf);
        }
    }
    const auto collect_fallback_leaf = [&](int leaf) {
        const SourceReachRemoteLeafPrep &rp = prep.remote[(size_t) leaf];
        if(rp.node_h > 0.0 &&
           map_overlap(rp.center[0] - pos[0], rp.center[1] - pos[1], rp.center[2] - pos[2],
                       rp.half_len, rp.half_len, rp.half_len, rp.node_h)) {
            out_leaves.push_back(leaf);
        }
    };
    if(prep.fb_l2.empty()) {
        for(int leaf : prep.fallback_leaves) {collect_fallback_leaf(leaf);}
    } else {
        const auto cluster_overlaps = [&](const SourceReachFallbackCluster &c) {
            double dx = c.center[0] - pos[0];
            double dy = c.center[1] - pos[1];
            double dz = c.center[2] - pos[2];
            nearest_image(dx, dy, dz);
            double adx, ady, adz;
            gx_extended_wrapped_separation(dx, dy, dz, c.half_ext[0], &adx, &ady, &adz);
            return adx <= c.half_ext[0] && ady <= c.half_ext[1] && adz <= c.half_ext[2];
        };
        for(const auto &c2 : prep.fb_l2) {
            if(!cluster_overlaps(c2)) {continue;}
            for(int j = c2.first; j < c2.first + c2.count; j++) {
                const auto &c1 = prep.fb_l1[j];
                if(!cluster_overlaps(c1)) {continue;}
                for(int k = c1.first; k < c1.first + c1.count; k++) {
                    collect_fallback_leaf(prep.fallback_leaves[k]);
                }
            }
        }
    }
}

int source_reach_map_mark_stale(int leaf)
{
    if(leaf < 0 || leaf >= (int) g_stale.size()) {return 0;}
    unsigned char expected = 0;
    if(__atomic_compare_exchange_n(&g_stale[leaf], &expected, (unsigned char) 1, false,
                                   __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        __atomic_fetch_add(&g_stale_count, 1, __ATOMIC_RELAXED);
        __atomic_add_fetch(&g_stale_epoch, (uint64_t) 1, __ATOMIC_RELEASE);
        return 1;
    }
    return 0;
}

int source_reach_map_is_stale(int leaf)
{
    return leaf >= 0 && leaf < (int) g_stale.size() && __atomic_load_n(&g_stale[leaf], __ATOMIC_RELAXED) != 0;
}

int source_reach_map_tests_members(void)
{
    return (g_valid && g_now_ti == All.Ti_Current) ? 1 : 0;
}

int source_reach_map_member_covered(int i, double reach, double growth_rate)
{
    if(!source_reach_map_tests_members()) {return 1;}   /* nothing will rely on the map before it is rebuilt */
    if(i < 0 || i >= g_covered_npart) {return 0;}
    const double covered = (double) g_covered[i];
    if(!(covered >= 0)) {return 0;}   /* not a member at the build */
    if(reach <= covered) {return 1;}
    /* Grown by drift alone it may reach covered grown at its own rate, which the leaf's divVmax bounds; the map already allows
       for that, both where the member is listed and in the test that left it out. */
    const double grown = grown_radius(covered, growth_rate * g_now_drift);
    return (grown >= 0 && reach <= grown) ? 1 : 0;
}

void source_reach_map_swap_slots(int i, int j)
{
    const bool have_i = i >= 0 && i < g_covered_npart;
    const bool have_j = j >= 0 && j < g_covered_npart;
    if(have_i && have_j) {std::swap(g_covered[i], g_covered[j]);}
    else if(have_i) {g_covered[i] = -1.0f;}
    else if(have_j) {g_covered[j] = -1.0f;}
}

void source_reach_map_clear_slot(int i)
{
    if(i >= 0 && i < g_covered_npart) {g_covered[i] = -1.0f;}
}


SourceReachCoverage source_reach_map_coverage()
{
    return source_reach_map_tests_members()
        ? SourceReachCoverage{g_covered_npart ? g_covered : nullptr, g_covered_npart, g_now_drift} : SourceReachCoverage{};
}

int source_reach_map_scratch_trim_if_idle(void)
{
    if(g_srm_scratch_in_use_depth > 0) {return 0;}
    const size_t held = g_srm_top_workspace.total_bytes()
                      + g_srm_build_scratch.total_bytes()
                      + g_srm_recv_scratch.total_bytes();
    if(held == 0) {return 0;}
    if(Kokkos::is_initialized() && !Kokkos::is_finalized()) {
        try {Kokkos::fence("srm_scratch_trim");}
        catch(...) {gizmo_fatal_fast_exit(90009201, "SRM scratch trim fence failed");}
    }
    g_srm_top_workspace.release_unfenced();
    g_srm_build_scratch.release_all_unfenced();
    g_srm_recv_scratch.release_all_unfenced();
    return 1;
}

void source_reach_map_release()
{
    g_srm_contributions.release();
    release_all();
    (void) source_reach_map_scratch_trim_if_idle();
    g_build_gen++;
    g_split_prep_cache.valid = 0;
    g_srm_device_outgoing.release();
    g_srm_device_incoming.release();
    srm_pin_slab_release();
}
