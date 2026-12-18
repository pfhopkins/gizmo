/* Source-reach map: exact routing of SYMMETRIC queries to remote top leaves (see source_reach_map.h). */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <cmath>
#include <chrono>
#include <vector>
#include <new>
#include <memory>
#include <memory_resource>
#include <iterator>
#include <set>
#include <algorithm>
#include <atomic>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_functions.h"   /* aggregate_radius_bound */
#include "../gravity/forcetree.h"         /* force_hmax_per_type_particle_radius, tree_lifetime_drift */
#include "../system/mpi_alltoallv_typed.h" /* gizmo_mpi_alltoallv_p2p */
#include "ghost_exchange_functions.h"     /* gx_extended_overlap_wrap_and_test, gx_extended_wrapped_separation */
#include "ghost_symlist_lifecycle.h"      /* gizmo_ghost_safety_factor */
#include "mode_b_local_walker.h"          /* ModeBTopleafMap */
#include "../gravity/gpu_topology_finalize.h"  /* compact live top-node snapshot */
#include "../gravity/gpu_gravity_tree.h"  /* host AoS lease for the node-array fallbacks */
#include "../system/gpu_particles_arena.h" /* gizmo_gpu_memory_is_host_coherent */
#include "source_reach_map.h"

namespace {

/* What the owner of top leaf T tells the owner of top leaf U: the members of T that may reach U's cube before the tree
 * is rebuilt -- a box of their positions at the build, as offsets from T's (fixed) centre rounded outward, and their
 * largest radius per type at the build, rounded up (-1 = no such member). */
struct SourceReachEntry {
    int t_leaf, u_leaf;
    float lo[3], hi[3];
    float reach[6];
};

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
double g_tb_all = 0;                             /* the slowest rank's tree build time, from the last discovery vote */
double g_E_tree = 0;              /* corridor imbalance (slowest - fastest rank) summed over the current tree so far */
int g_n_tree = 0;                 /* the symmetric discoveries in that sum */
int g_map_this_tree = 0;          /* the current tree has a map */
double g_E_off_last = 0;          /* that sum over the last tree, or tree part, without a map */
int g_n_off_last = 0;             /* its discoveries */
double g_E_nogain = -1;           /* the unmapped imbalance at which the map last proved not worth its cost */
double g_B_all = -1;              /* the map's build cost, slowest rank (-1: never built) */
double g_e_fresh = -1;            /* corridor imbalance of the first discovery on the current map (-1: none yet) */
double g_q_fresh = 0;             /* that discovery's largest per-rank query count */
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
static inline int srm_release_initial(void) { return srm_discrete_hbm_world() ? 4 : 2; }
static inline int srm_release_factor(void)  { return srm_discrete_hbm_world() ? 4 : 2; }
static inline int srm_release_max(void)     { return srm_discrete_hbm_world() ? 1024 : 16; }
int g_vol_censored_release_backoff = 0; /* initialized lazily via srm_release_initial() */
int g_vol_censored_released = 0;  /* 1 after releasing a volume-censored latch, until an unmapped tree completes cleanly */
double g_E_decay = 0;             /* imbalance above that, summed since: the map's decay, to set against a rebuild */
integertime g_build_ti = 0;
double g_lifetime_drift = 0.0;    /* undilated drift factor over the tree's expected lifetime, from the build */
double g_scale_max = 1.0;         /* the largest j-side reach scale the lists cover */
std::vector<float> g_widen_allowed, g_growth_allowed;   /* per top leaf: motion and growth (divVmax x drift) the build allowed for */
std::vector<unsigned char> g_stale;                      /* per top leaf */
int g_stale_count = 0;                                   /* count of stale leaves on this rank (atomic) */
long g_build_hmax_gen = -1;                              /* force_hmax_refresh_generation() when current map was built */
int g_b_dirty = 0;                                       /* 1 if g_b_local changed since last g_B_all sync (rank-uniform) */
int g_unused_mapped_trees = 0;                           /* consecutive mapped trees with zero symmetric discoveries (rank-uniform) */
constexpr long long SRM_STALE_REFRESH_INV_FRAC = 20;     /* defensive refresh at >= 5% stale top leaves (if built pre-density) */
constexpr long long SRM_STALE_REFRESH_ACTIVE_INV_FRAC = 20; /* ...and >= 5% of All.TotNumPart active globally */
/* Build guards (engineering limits, not bounds): a leaf whose lists would go to more leaves than this is left on the node
 * bound on every rank; a rank listing more entries than this in total, or still listing after a multiple of the tree build
 * time when the map was turned on by a volume-stopped probe, fails the build (the map is then off until it is shown to pay). */
constexpr long long SRM_BUILD_MAX_DESTS_PER_LEAF = 8192;
constexpr long long SRM_MAX_ENTRIES_PER_RANK = 1LL << 25;
constexpr long long SRM_MAX_BATCH_WORK = 1LL << 23;       /* cap staged candidate pairs per batch (~320 MB) before collective fail */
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
/* Sender certificates have a separate sublimit inside the exchange budget. */
constexpr size_t SRM_CACHE_BYTES = 20u << 20;
struct SourceReachMemberInput {
    double pos[3], radius;
    int type, slot;
};
struct SourceReachCertificate {
    int leaf = -1, members = -1;
    float widen = 0, growth = 0;
    double max_test = 0;
    SourceReachEntry envelope{};
    std::unique_ptr<SourceReachMemberInput[]> inputs;
    std::unique_ptr<SourceReachEntry[]> entries;
    size_t n_entries = 0, remote_entries = 0;
    uint64_t coverage_generation = 0;
    bool reused = false;
};
struct SourceReachCacheCandidate {
    const SourceReachCertificate *old = nullptr;
    size_t count = 0, matches = 0, cursor = 0;
};

size_t certificate_payload_bytes(const SourceReachCertificate &cert)
{
    return cert.members < 0 ? 0 : (size_t)cert.members * sizeof(SourceReachMemberInput) +
                                  cert.n_entries * sizeof(SourceReachEntry);
}

void retire_certificate(SourceReachCertificate &cert)
{
    const int leaf = cert.leaf;
    cert = SourceReachCertificate{};
    cert.leaf = leaf;
}

std::vector<SourceReachCertificate> g_certificates;
std::vector<int> g_exchange_owners;
bool g_have_delta_base = false;   /* rank-uniform, published after the exchange */
struct SourceReachGeometry {
    double box[4], max_radius, scale;
    bool operator==(const SourceReachGeometry &other) const {
        return std::equal(box, box + 4, other.box) && max_radius == other.max_radius && scale == other.scale;
    }
};
SourceReachGeometry g_cache_geometry{};

/* Limit combined rank-local exchange storage to the old wire ceiling in bytes.
 * Charge receiver allocations at allocation time, including index nodes and the
 * old and new buckets held during replacement. Reserve room for sender history
 * and for the legacy GPU receive mirror (including its capacity high-water mark). */
constexpr size_t SRM_EXCHANGE_BYTES = (size_t)SRM_MAX_ENTRIES_PER_RANK * sizeof(SourceReachEntry);

class SourceReachExchangeBudget final : public std::pmr::memory_resource {
public:
    size_t used = 0;
    size_t reserved = SRM_CACHE_BYTES;

private:
    void *do_allocate(size_t bytes, size_t alignment) override
    {
        if(reserved > SRM_EXCHANGE_BYTES || used > SRM_EXCHANGE_BYTES - reserved ||
           bytes > SRM_EXCHANGE_BYTES - reserved - used) {throw std::bad_alloc();}
        void *ptr = std::pmr::new_delete_resource()->allocate(bytes, alignment);
        used += bytes;
        return ptr;
    }

    void do_deallocate(void *ptr, size_t bytes, size_t alignment) override
    {
        std::pmr::new_delete_resource()->deallocate(ptr, bytes, alignment);
        used -= bytes;
    }

    bool do_is_equal(const std::pmr::memory_resource &other) const noexcept override {return this == &other;}
};

SourceReachExchangeBudget g_exchange_budget;
using ReachBucket = std::pmr::vector<SourceReachEntry>;
std::pmr::vector<ReachBucket> g_recv_buckets(&g_exchange_budget);
std::pmr::set<std::pair<int, int>> g_recv_destinations(&g_exchange_budget); /* (source, destination) */
ReachBucket g_snapshot_recv(&g_exchange_budget);
size_t g_recv_entries = 0;
constexpr size_t SRM_REVERSE_COVER_BYTES = 4u << 20;
size_t g_snapshot_mirror_capacity[8] = {};
bool g_snapshot_recv_valid = false;
bool g_snapshot_spans_valid = false;
uint64_t g_snapshot_static_gen = 1;

void clear_receive_history()
{
    std::pmr::vector<ReachBucket>(&g_exchange_budget).swap(g_recv_buckets);
    g_recv_destinations.clear();
    ReachBucket(&g_exchange_budget).swap(g_snapshot_recv);
    g_recv_entries = 0;
    g_snapshot_recv_valid = g_snapshot_spans_valid = false;
    ++g_snapshot_static_gen;
}

const ReachBucket &receive_bucket(int leaf)
{
    return g_recv_buckets[(size_t)leaf];
}

float *g_covered = nullptr;  /* shared with the GPU hmax coverage check */
int g_covered_capacity = 0;
int g_covered_npart = 0;   /* live slots at build, -1 radius for absent members */
uint64_t g_coverage_generation = 0;
bool g_coverage_complete = false; /* Every covered slot has a certificate entry. */
void clear_reuse_history()
{
    std::vector<SourceReachCertificate>().swap(g_certificates);
    std::vector<int>().swap(g_exchange_owners);
    g_have_delta_base = false;
    g_coverage_complete = false;
}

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
std::vector<SourceReachReverseSpan> g_reverse_spans;
std::vector<SourceReachFallbackCluster> g_reverse_l1, g_reverse_l2;
bool g_reverse_built = false;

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
inline void nearest_image(double &dx, double &dy, double &dz)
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
inline int map_overlap(double dx, double dy, double dz, double hwx, double hwy, double hwz, double R)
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
inline void map_separation(double dx, double dy, double dz, double hwx, double *ax, double *ay, double *az)
{
#if !(defined(BOX_SHEARING) && (BOX_SHEARING > 1))
    if(__builtin_expect(fabs(dx) > boxSize_X || fabs(dy) > boxSize_Y || fabs(dz) > boxSize_Z, 0)) {
        nearest_image(dx, dy, dz);
    }
#endif
    gx_extended_wrapped_separation(dx, dy, dz, hwx, ax, ay, az);
}
inline double wall_seconds(void) {return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}

inline float float_at_or_above(double x) {float f = (float) x; return ((double) f >= x) ? f : nextafterf(f, INFINITY);}
inline float float_at_or_below(double x) {float f = (float) x; return ((double) f <= x) ? f : nextafterf(f, -INFINITY);}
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
            if((steps++ & 255) == 0) {
                if(__atomic_load_n(stop_all, __ATOMIC_RELAXED)) {return false;}
                if(deadline > 0 && wall_seconds() > deadline) {
                    __atomic_store_n(stop_all, 1, __ATOMIC_RELAXED);
                    return false;
                }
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

/* Exact destination subsets can differ even when these aggregate bounds agree.
 * Only identical member inputs and allowances can skip the exact evaluator. */
bool same_member_input(const SourceReachMemberInput &a, const SourceReachMemberInput &b)
{
    return a.type == b.type && a.radius == b.radius && std::equal(a.pos, a.pos + 3, b.pos);
}

bool same_entry(const SourceReachEntry &a, const SourceReachEntry &b)
{
    return a.u_leaf == b.u_leaf && std::memcmp(a.lo, b.lo, sizeof(a.lo)) == 0 &&
           std::memcmp(a.hi, b.hi, sizeof(a.hi)) == 0 && std::memcmp(a.reach, b.reach, sizeof(a.reach)) == 0;
}

/* Build this rank's lists for its own leaves T.  Returns 0 on success; 1 if a member's reach cannot be bounded, an
 * allocation failed or a build guard tripped; 2 if a member is not at the current time (a moment refresh mid-step: the
 * next tree build can succeed).  A leaf whose lists would go to more than SRM_BUILD_MAX_DESTS_PER_LEAF leaves is flagged
 * in `aborted` and lists nothing (the node bound applies to it on every rank).  The deadline (only while the no-map
 * baseline is a volume-stopped probe) and rank entry budget abort early before unbounded work accumulates. */
int build_own_lists(std::vector<std::vector<SourceReachEntry>> &per_thread, const ModeBHostTreeView *hv,
                    std::vector<unsigned char> &aborted, double t_start, double &stage_done,
                    std::vector<SourceReachCertificate> &certs, std::vector<SourceReachCacheCandidate> &candidates,
                    std::vector<unsigned char> &dirty)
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
    std::vector<GpuSourceReachParticle> g_srm_staged_p;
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

    if(ThisTask == 0) {stage_done = MPI_Wtime();}
    int failed = 0, behind = 0, stop_all = 0;
    std::atomic<long long> n_entries(0);
    const double deadline = (g_off_vol_censored || g_cur_vol_censored) ? t_start + DMAX(4.0 * g_tb_local, 5.0) : -1.0;
    std::vector<size_t> leaf_nm;
    try {
        leaf_nm.assign((size_t) n_own, 0);
    } catch(...) {
        return 1;
    }

    /* Use the exact gather order. Check positions, effective radii and types
     * for wire reuse, and slot identity separately for coverage reuse. */
    auto walk_members = [&](int leaf, auto &&visit) {
        const int node = DomainNodeIndex[leaf], off = node - base;
        const bool in_view = use_hv && off >= 0 && off < hv_nnodes;
        const int stop = in_view ? hv_nodes[off].sibling : Nodes[node].u.d.sibling;
        int p = in_view ? hv_nodes[off].nextnode : Nodes[node].u.d.nextnode;
        unsigned int visits = 0;
        while(p >= 0 && p != stop) {
            if(deadline > 0 && (visits++ & 255) == 0) {
                if(__atomic_load_n(&stop_all, __ATOMIC_RELAXED)) {return false;}
                if(wall_seconds() > deadline) {
                    __atomic_store_n(&stop_all, 1, __ATOMIC_RELAXED);
                    return false;
                }
            }
            if(p < tree_slots) {
                if(p >= g_covered_npart) {return false;}
                const bool staged = srm_p && p < srm_n;
                if((use_hv ? hv_father[p] : Father[p]) >= 0 &&
                   (staged ? srm_p[p].type >= 0 : P[p].Mass > 0)) {
                    visit(p, staged);
                }
                p = use_hv ? hv_nextnode[p] : Nextnode[p];
            } else if(p >= base && p < local_end) {
                const int p_off = p - base;
                p = (use_hv && p_off >= 0 && p_off < hv_nnodes) ? hv_nodes[p_off].nextnode : Nodes[p].u.d.nextnode;
            } else {break;}
        }
        return true;
    };
    auto member_input = [&](int p, bool staged) {
        SourceReachMemberInput input;
        for(int k = 0; k < 3; k++) {input.pos[k] = staged ? srm_p[p].pos[k] : (double)P[p].Pos[k];}
        input.radius = SOURCE_REACH_RADIUS_MARGIN * (staged ? srm_p[p].radius : force_hmax_per_type_particle_radius(p));
        input.slot = p;
        input.type = staged ? srm_p[p].type : (int)P[p].Type;
        return input;
    };

    bool lost_destinations = false;
    for(size_t u = 0; !g_certificates.empty() && u < g_exchange_owners.size(); u++) {
        if(g_exchange_owners[u] == ThisTask && DomainTask[u] != ThisTask) {lost_destinations = true; break;}
    }

    const bool keep_coverage = g_coverage_complete;
    int invalid_link = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) reduction(|:invalid_link, behind)
#endif
    for(int s = 0; s < n_own; s++) {
        if(__atomic_load_n(&stop_all, __ATOMIC_RELAXED)) {continue;}
        const int t = g_own[s].leaf;
        auto old = std::lower_bound(g_certificates.begin(), g_certificates.end(), t,
                                    [](const SourceReachCertificate &c, int leaf) {return c.leaf < leaf;});
        bool clean = !certs.empty() && old != g_certificates.end() && old->leaf == t && old->members >= 0 &&
                     old->widen == g_widen_allowed[t] && old->growth == g_growth_allowed[t];
        size_t count = 0;
        if(!walk_members(t, [&](int p, bool staged) {
            if(clean) {
                if(staged ? srm_p[p].behind : P[p].Ti_current != All.Ti_Current) {behind = 1;}
                const auto input = member_input(p, staged);
                clean = count < (size_t)old->members && same_member_input(input, old->inputs[count]);
                if(clean && (!keep_coverage || old->coverage_generation != g_coverage_generation ||
                             input.slot != old->inputs[count].slot ||
                             g_covered[p] != float_at_or_below(input.radius))) {
                    if(keep_coverage) {clean = false;}
                    else {
                        old->inputs[count].slot = p;
                        g_covered[p] = float_at_or_below(input.radius);
                    }
                }
            }
            count++;
        })) {invalid_link = 1;}
        clean = clean && count == (size_t)old->members;
        if(clean && count > 0 && lost_destinations) {
            /* Cold lists contain remote destinations only. Re-evaluate if a
             * formerly local destination enters the exact builder's walk. */
            const int node = DomainNodeIndex[t], off = node - base;
            const bool in_view = use_hv && off >= 0 && off < hv_nnodes;
            double center[3];
            for(int k = 0; k < 3; k++) {center[k] = in_view ? hv_nodes[off].center[k] : (double)Nodes[node].center[k];}
            const double h = 0.5 * (in_view ? hv_nodes[off].len : (double)Nodes[node].len), hw[3] = {h, h, h};
            const auto &bounds = old->envelope;
            double tight_center[3], tight_half[3];
            for(int k = 0; k < 3; k++) {
                tight_center[k] = center[k] + 0.5 * ((double)bounds.lo[k] + bounds.hi[k]);
                tight_half[k] = 0.5 * ((double)bounds.hi[k] - bounds.lo[k]);
            }
            const bool finished = for_remote_leaves_near<true>(center, hw, old->max_test, [&](int u, const double uc[3], double uh) {
                if(g_exchange_owners[u] != ThisTask) {return 1;}
                /* The box and type maxima only help rule out newly remote
                 * destinations. A possible hit still goes through the exact builder. */
                double distance[3];
                map_separation(uc[0] - tight_center[0], uc[1] - tight_center[1], uc[2] - tight_center[2],
                               uh + tight_half[0], &distance[0], &distance[1], &distance[2]);
                for(int k = 0; k < 3; k++) {
                    const double extent = uh + tight_half[k] + old->max_test;
                    const double roundoff = 1.0e-12 * (fabs(uc[k]) + fabs(center[k]) + fabs(tight_center[k]) +
                                        extent + fabs(boxSize_X) + fabs(boxSize_Y) + fabs(boxSize_Z));
                    if(distance[k] > extent + roundoff) {return 1;}
                }
                clean = false;
                return 0;
            }, deadline, &stop_all);
            clean = clean && finished;
        }
        if(clean) {
            certs[s] = std::move(*old);
            certs[s].reused = true;
            certs[s].coverage_generation = g_coverage_generation;
            old->members = -1;
            old->n_entries = 0;
            dirty[t] = 0;
        } else {
            leaf_nm[s] = count;
        }
    }

    if(invalid_link || __atomic_load_n(&stop_all, __ATOMIC_RELAXED)) {return 1;}
    if(behind) {return 2;}
    if(keep_coverage) {
        /* Certificates moved above have unchanged slots. Retire only slots
         * from replaced or departed certificates before any dirty gather. */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
        for(size_t i = 0; i < g_certificates.size(); ++i) {
            const auto &old = g_certificates[i];
            for(int m = 0; m < old.members; ++m) {g_covered[old.inputs[m].slot] = -1.0f;}
        }
    }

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
    if(!failed && !behind && !certs.empty()) {
        /* Exact wire lists can stay clean even if their inputs drifted. Compare
         * before retiring the old payload, then release it before admitting replacements. */
        for(const auto &old : g_certificates) {
            const int slot = own_slot(old.leaf);
            if(slot >= 0 && old.members >= 0 && certs[slot].members < 0) {candidates[slot].old = &old;}
        }
        const int nthr = (int)per_thread.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(nthr > 1)
#endif
        for(int tid = 0; tid < nthr; tid++) {
            for(const auto &e : per_thread[tid]) {
                auto &c = candidates[own_slot(e.t_leaf)];
                __atomic_fetch_add(&c.count, (size_t)1, __ATOMIC_RELAXED);
                if(c.old && c.old->n_entries) {
                    const auto *first = c.old->entries.get(), *end = first + c.old->n_entries;
                    const auto *prev = std::lower_bound(first, end, e.u_leaf,
                        [](const SourceReachEntry &entry, int u) {return entry.u_leaf < u;});
                    if(prev != end && same_entry(*prev, e)) {
                        __atomic_fetch_add(&c.matches, (size_t)1, __ATOMIC_RELAXED);
                    }
                }
            }
        }
        size_t live_bytes = certs.capacity() * sizeof(SourceReachCertificate) +
                            g_exchange_owners.capacity() * sizeof(int) + candidates.capacity() * sizeof(SourceReachCacheCandidate);
        for(int s = 0; s < n_own; s++) {
            auto &cert = certs[s];
            live_bytes += certificate_payload_bytes(cert);
            const auto &c = candidates[s];
            if(!aborted[s] && c.old && c.count == c.matches) {
                size_t before = 0;
                for(size_t i = 0; i < c.old->n_entries; i++) {
                    before += DomainTask[c.old->entries[i].u_leaf] != ThisTask;
                }
                if(before == c.count) {dirty[cert.leaf] = 0;}
            }
        }
        std::vector<SourceReachCertificate>().swap(g_certificates);
        /* Leave room for the next build's candidate and certificate metadata.
         * The old payload and replacement payload never compete for this budget. */
        const size_t metadata_reserve = certs.capacity() * sizeof(SourceReachCertificate);
        size_t admitted_bytes = live_bytes + metadata_reserve;
        for(int s = 0; s < n_own; s++) {
            auto &cert = certs[s];
            if(cert.members >= 0 || aborted[s]) {continue;}
            const size_t nm = leaf_nm[s], ne = candidates[s].count;
            const size_t bytes = nm * sizeof(SourceReachMemberInput) + ne * sizeof(SourceReachEntry);
            if(admitted_bytes > SRM_CACHE_BYTES || bytes > SRM_CACHE_BYTES - admitted_bytes) {continue;}
            try {
                if(nm) {cert.inputs.reset(new SourceReachMemberInput[nm]);}
                if(ne) {cert.entries.reset(new SourceReachEntry[ne]);}
                cert.members = (int)nm;
                cert.n_entries = cert.remote_entries = ne;
                cert.coverage_generation = g_coverage_generation;
                cert.widen = g_widen_allowed[cert.leaf];
                cert.growth = g_growth_allowed[cert.leaf];
                admitted_bytes += bytes;
            } catch(const std::bad_alloc &) {cert.inputs.reset(); cert.entries.reset();}
        }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(nthr > 1)
#endif
        for(int tid = 0; tid < nthr; tid++) {
            for(const auto &e : per_thread[tid]) {
                const int s = own_slot(e.t_leaf);
                auto &cert = certs[s];
                if(cert.members >= 0) {
                    const size_t i = __atomic_fetch_add(&candidates[s].cursor, (size_t)1, __ATOMIC_RELAXED);
                    cert.entries[i] = e;
                }
            }
        }
        int cert_behind = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
        for(int s = 0; s < n_own; s++) {
            auto &cert = certs[s];
            if(cert.members <= 0 || cert.reused) {continue;}
            const int t = cert.leaf, node = DomainNodeIndex[t], off = node - base;
            const bool in_view = use_hv && off >= 0 && off < hv_nnodes;
            double center[3];
            for(int k = 0; k < 3; k++) {center[k] = in_view ? hv_nodes[off].center[k] : (double)Nodes[node].center[k];}
            double lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
            double rr[6] = {-1, -1, -1, -1, -1, -1};
            size_t i = 0;
            const bool completed = walk_members(t, [&](int p, bool staged) {
                const auto input = member_input(p, staged);
                cert.inputs[i++] = input;
                double x = input.pos[0] - center[0], y = input.pos[1] - center[1], z = input.pos[2] - center[2];
                nearest_image(x, y, z);
                const double offset[3] = {x, y, z};
                for(int k = 0; k < 3; k++) {lo[k] = DMIN(lo[k], offset[k]); hi[k] = DMAX(hi[k], offset[k]);}
                if(input.type >= 0 && input.type < 6) {rr[input.type] = DMAX(rr[input.type], input.radius);}
                const double test = g_scale_max * grown_radius(input.radius, cert.growth) + cert.widen;
                cert.max_test = DMAX(cert.max_test, test);
            });
            if(!completed || i != (size_t)cert.members) {
                cert.members = -1;
                cert.n_entries = cert.remote_entries = 0;
                cert.inputs.reset();
                cert.entries.reset();
                __atomic_store_n(&stop_all, 1, __ATOMIC_RELAXED);
                __atomic_store_n(&cert_behind, 1, __ATOMIC_RELAXED);
                continue;
            }
            cert.envelope = finalize_source_reach_entry(t, -1, lo, hi, rr);
            if(cert.n_entries > 1) {
                auto *entries = cert.entries.get();
                std::sort(entries, entries + cert.n_entries,
                          [](const SourceReachEntry &a, const SourceReachEntry &b) {return a.u_leaf < b.u_leaf;});
            }
        }
        if(cert_behind) {behind = 1;}
    }
    return failed ? 1 : (behind ? 2 : 0);
}

inline bool by_u_then_t(const SourceReachEntry &a, const SourceReachEntry &b) {return a.u_leaf < b.u_leaf || (a.u_leaf == b.u_leaf && a.t_leaf < b.t_leaf);}

/* Source dirty bits are collective replacement markers, including empty
 * replacements. The reverse index finds the old destinations of such sources.
 * Destination ownership changes independently retire the old local buckets. */
void replace_receive_buckets(ReachBucket &incoming, const std::vector<unsigned char> &dirty, bool delta)
{
    std::pmr::set<int> touched(&g_exchange_budget);
    if(delta) {
        for(int t = 0; t < NTopleaves; ++t) {
            if(dirty[t] || g_exchange_owners[t] != DomainTask[t]) {
                auto it = g_recv_destinations.lower_bound({t, 0});
                for(; it != g_recv_destinations.end() && it->first == t; ++it) {
                    touched.insert(it->second);
                }
            }
            if(g_exchange_owners[t] == ThisTask && DomainTask[t] != ThisTask && !receive_bucket(t).empty()) {
                touched.insert(t);
            }
        }
    } else {
        g_recv_buckets.resize((size_t)NTopleaves);
    }
    std::sort(incoming.begin(), incoming.end(), by_u_then_t);
    for(const auto &entry : incoming) {touched.insert(entry.u_leaf);}
    if(touched.empty()) {return;}

    /* Stage all replacements, then publish by swapping bucket descriptors.
     * Build and publication run outside the discovery reader regions. */
    std::pmr::vector<ReachBucket> staged(&g_exchange_budget);
    staged.resize(touched.size());
    auto next = incoming.begin();
    size_t slot = 0;
    for(int u : touched) {
        const auto first = next;
        while(next != incoming.end() && next->u_leaf == u) {++next;}
        auto &bucket = staged[slot++];
        if(DomainTask[u] != ThisTask) {continue;}
        const auto &old = receive_bucket(u);
        auto keep = [&](const SourceReachEntry &entry) {
            const int t = entry.t_leaf;
            return !dirty[t] && g_exchange_owners[t] == DomainTask[t];
        };
        const size_t retained = delta ? (size_t)std::count_if(old.begin(), old.end(), keep) : 0;
        bucket.reserve(retained + (size_t)(next - first));
        auto fresh = first;
        for(const auto &entry : old) {
            if(!keep(entry)) {continue;}
            while(fresh != next && fresh->t_leaf < entry.t_leaf) {bucket.push_back(*fresh++);}
            if(fresh != next && fresh->t_leaf == entry.t_leaf) {bucket.push_back(*fresh++);}
            else {bucket.push_back(entry);}
        }
        bucket.insert(bucket.end(), fresh, next);
    }
    slot = 0;
    for(int u : touched) {
        auto &old = g_recv_buckets[u];
        auto &bucket = staged[slot++];
        for(const auto &entry : old) {g_recv_destinations.erase({entry.t_leaf, u});}
        for(const auto &entry : bucket) {g_recv_destinations.emplace(entry.t_leaf, u);}
        g_recv_entries -= old.size();
        g_recv_entries += bucket.size();
        old.swap(bucket);
    }
    g_snapshot_recv_valid = g_snapshot_spans_valid = false;
    ++g_snapshot_static_gen;
    ReachBucket(&g_exchange_budget).swap(g_snapshot_recv);
}

void release_all(bool keep_history = false)
{
    if(!keep_history) {
        clear_reuse_history();
        clear_receive_history();
        std::vector<TopTreeWalkNode>().swap(g_top_walk);
    }
    std::vector<SourceReachReverseSpan>().swap(g_reverse_spans);
    std::vector<SourceReachFallbackCluster>().swap(g_reverse_l1);
    std::vector<SourceReachFallbackCluster>().swap(g_reverse_l2);
    g_reverse_built = false;
    g_valid = 0;
    g_build_hmax_gen = -1;
    __atomic_store_n(&g_stale_count, 0, __ATOMIC_RELAXED);
    g_snapshot_spans_valid = false;
    std::vector<OwnLeaf>().swap(g_own);
    std::vector<int>().swap(g_leaf_to_own_slot);
    if(!keep_history) {
        if(g_covered) {gizmo_gpu_free_shared(g_covered); g_covered = nullptr;}
        g_covered_capacity = g_covered_npart = 0;
        g_coverage_complete = false;
    }
    std::vector<float>().swap(g_widen_allowed);
    std::vector<float>().swap(g_growth_allowed);
    std::vector<unsigned char>().swap(g_stale);
    std::vector<float>().swap(g_top_enclose);
    g_map = nullptr;
}

/* A build that did not complete, from the vote all ranks agree on: 1 = not possible on this tree (a partial tree, members
 * behind the current time), retried at the next tree; 0 = it failed doing the work (allocation, a reach that cannot be
 * bounded, an exchange too large, or a configuration where it can never work): its time is charged as the map's cost and
 * the map is off until the corridor imbalance again exceeds both that cost and the imbalance it was wanted at. */
void build_failed(int vote, double t_call, bool keep_history = false)
{
    g_tree_ti = -1;   /* not repeated before the next tree */
    if(vote == 0 && g_wanted) {
        const double t_failed = MPI_Wtime() - t_call;
        g_b_local = g_map_this_tree ? g_b_local + t_failed : t_failed;   /* every attempt of this tree, as for a successful build */
        g_b_dirty = 1;
        g_wanted = 0; g_E_nogain = (!g_map_this_tree && g_n_tree > 0) ? DMAX(g_E_off_last, g_E_tree) : g_E_off_last;
        if(ThisTask == 0) {printf("source-reach map: off (its build failed)\n"); fflush(stdout);}
    }
    release_all(keep_history);
}

/* A time in microseconds for the gate's 64-bit vote. */
inline long long vote_us(double t) {return (t > 0) ? (long long) (t * 1.0e6) : 0;}

/* Build the map now at All.Ti_Current (collective; caller already verified g_wanted). */
void build_now(int usable)
{
    g_valid = 0;
    g_now_ti = -1;
    const double t_call = MPI_Wtime();
    const double t_wall0 = wall_seconds();
    const bool time_split = ThisTask == 0;
    double t_stage_done = 0.0, t_lists_done = 0.0, t_top_done = 0.0, t_cov_done = 0.0;
    /* each vote: 2 = go on, 1 = not possible on this tree, 0 = failed (build_failed); MPI_MIN takes the worst */
    int ok = (usable && NTopleaves > 0 && All.TreeNodeIndexBase > 0 && Nodes != NULL && Nextnode != NULL) ? 2 : 1;
    if(NTask <= 1) {ok = 0;}   /* no other rank to route to */
#if defined(BOX_SHEARING) && (BOX_SHEARING > 1)
    ok = 0;   /* the shear offset moves the radial wrap over the tree's lifetime, which no particle motion bound covers: node bound */
#endif
    /* The owned-subtree lists and the top-node pass read the node arrays wherever the Mode-B host view is absent;
       only materialize on an eligible build and charge the lease into t_call so the adaptive gate sees it. */
    const ModeBHostTreeView *hv = ok == 2 ? mode_b_host_tree_view_if_ready() : nullptr;
    if(ok == 2 && !hv && !gpu_gravity_tree_ensure_host_aos("source_reach_map_build")) {ok = 0;}
    const double t_view_done = time_split ? MPI_Wtime() : 0.0;
    int ok_all = 0;
    MPI_Allreduce(&ok, &ok_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(ok_all < 2) {
        /* An ineligible tree has yet to touch the committed exchange. */
        build_failed(ok_all, t_call, ok_all == 1 && g_have_delta_base);
        return;
    }

    tree_lifetime_ensure();   /* collective, rank-uniform here: run before any fallible local setup */
    const double t_vote_done = time_split ? MPI_Wtime() : 0.0;
    g_build_ti = All.Ti_Current;
    g_lifetime_drift = tree_lifetime_drift();
    g_scale_max = gizmo_ghost_safety_factor() * gizmo_ghost_safety_factor();
    std::vector<int> send_counts, recv_counts, send_offsets, recv_offsets, ab_counts, ab_offsets, ab_all;
    ReachBucket outgoing(&g_exchange_budget);
    std::vector<SourceReachCertificate> certs;
    std::vector<SourceReachCacheCandidate> candidates;
    std::vector<unsigned char> dirty;
    std::vector<std::vector<SourceReachEntry>> per_thread;
    bool same_geometry = false;
    /* The box, positions and effective radii share comoving code units. Any
     * scale-factor dependence of drift or softening is in the checked inputs. */
    const SourceReachGeometry geometry = {{All.BoxSize, boxSize_X, boxSize_Y, boxSize_Z},
                                          All.MaxKernelRadius, g_scale_max};
    const bool had_delta_base = g_have_delta_base;
    std::vector<int> aborted_ids;   /* own leaves whose lists would go to too many leaves */
    try {
        if(NumPart > g_covered_capacity) {
            auto *grown = static_cast<float *>(gizmo_gpu_alloc_shared((size_t)NumPart * sizeof(float), "source_reach_coverage"));
            if(!grown) {throw std::bad_alloc();}
            if(g_covered) {gizmo_gpu_free_shared(g_covered);}
            g_covered = grown;
            g_covered_capacity = NumPart;
            g_coverage_complete = false;
        }
        g_covered_npart = NumPart;
        if(time_split) {t_cov_done = MPI_Wtime();}
        /* every buffer a collective below writes into is allocated here, before the first vote */
        g_map = &mode_b_topleaf_map_current();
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
        const ModeBHostNode *hnodes = (hv && hv->nodes) ? hv->nodes : nullptr;
        const int base = All.TreeNodeIndexBase;
        const int hnum = hnodes ? hv->num_nodes : 0;
        g_own.clear();
        g_leaf_to_own_slot.resize((size_t) NTopleaves);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(NTopleaves >= 4096)
#endif
        for(int t = 0; t < NTopleaves; t++) {
            g_leaf_to_own_slot[(size_t) t] = -1;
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
        {
            const int n_own = domain_collect_owned_topleaves(NULL, 0);
            std::vector<int> own_ids((size_t) n_own);
            const int wrote = (n_own > 0) ? domain_collect_owned_topleaves(own_ids.data(), n_own) : 0;
            g_own.reserve((size_t) wrote);
            for(int s = 0; s < wrote; s++) {
                const int t = own_ids[(size_t) s];
                const int no = DomainNodeIndex[t];
                const int off = no - base;
                const double len_l = (hnodes && off >= 0 && off < hnum) ? hnodes[off].len : (double) Nodes[no].len;
                OwnLeaf own; own.leaf = t; own.half_len = float_at_or_below(0.5 * len_l);
                own.recv_first = own.recv_end = 0;
                g_own.push_back(own);
                g_leaf_to_own_slot[(size_t) t] = s;
            }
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
        int geometry_changed = g_top_walk.size() != (size_t)NTopnodes ||
                               g_exchange_owners.size() != (size_t)NTopleaves ||
                               !(geometry == g_cache_geometry);
        const bool compare_walk = !geometry_changed;
        g_top_walk.resize((size_t) NTopnodes);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(NTopnodes >= 8192) reduction(|:geometry_changed)
#endif
        for(int k = 0; k < NTopnodes; k++) {
            TopTreeWalkNode tw;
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
            tw.next_rel = (tw.leaf < 0 && nxt >= base && nxt < base + NTopnodes) ? (nxt - base) : -1;
            tw.sib_rel  = (sib >= base && sib < base + NTopnodes) ? (sib - base) : -1;
            if(compare_walk) {
                const auto &old = g_top_walk[(size_t)k];
                geometry_changed |= old.half_len != tw.half_len || old.half_enclose != tw.half_enclose || old.leaf != tw.leaf ||
                    old.next_rel != tw.next_rel || old.sib_rel != tw.sib_rel ||
                    !std::equal(old.center, old.center + 3, tw.center);
            }
            g_top_walk[(size_t)k] = tw;
        }
        same_geometry = !geometry_changed;
        if(!same_geometry) {clear_reuse_history();}
#ifdef _OPENMP
        per_thread.resize(omp_get_max_threads());
#else
        per_thread.resize(1);
#endif
        dirty.resize((size_t)NTopleaves, 0);
        for(const auto &own : g_own) {dirty[own.leaf] = 1;}
        const size_t metadata = g_own.size() *
                                (sizeof(SourceReachCertificate) + sizeof(SourceReachCacheCandidate));
        const size_t owner_bytes = (size_t)NTopleaves * sizeof(int);
        if(metadata + owner_bytes <= SRM_CACHE_BYTES) {
            size_t used = g_certificates.capacity() * sizeof(SourceReachCertificate) + owner_bytes;
            if(metadata + used > SRM_CACHE_BYTES) {
                g_coverage_complete = false;
                std::vector<SourceReachCertificate>().swap(g_certificates);
                used = owner_bytes;
            }
            for(const auto &cert : g_certificates) {used += certificate_payload_bytes(cert);}
            for(auto it = g_certificates.rbegin(); metadata + used > SRM_CACHE_BYTES; ++it) {
                used -= certificate_payload_bytes(*it);
                if(it->members >= 0) {g_coverage_complete = false;}
                retire_certificate(*it);
            }
            try {
                certs.resize(g_own.size());
                candidates.resize(g_own.size());
                for(size_t i = 0; i < certs.size(); i++) {certs[i].leaf = g_own[i].leaf;}
                if(g_exchange_owners.empty()) {g_exchange_owners.resize(NTopleaves);}
            } catch(const std::bad_alloc &) {
                std::vector<SourceReachCertificate>().swap(certs);
                clear_reuse_history();
                same_geometry = false;
            }
        } else {
            clear_reuse_history();
            same_geometry = false;
        }
        if(!g_coverage_complete) {
            ++g_coverage_generation;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(g_covered_capacity >= 8192)
#endif
            for(int i = 0; i < g_covered_capacity; ++i) {g_covered[i] = -1.0f;}
        }
        std::vector<unsigned char> aborted(g_own.size(), 0);
        if(time_split) {t_top_done = MPI_Wtime();}
        const int lists = build_own_lists(per_thread, hv, aborted, t_wall0, t_stage_done, certs, candidates, dirty);
        if(time_split) {t_lists_done = MPI_Wtime();}
        if(lists == 1) {ok = 0;} else if(lists == 2 && ok > 1) {ok = 1;}
        for(size_t i = 0; i < aborted.size(); i++) {
            if(aborted[i]) {aborted_ids.push_back(g_own[i].leaf);}
        }
    } catch(const std::bad_alloc &) {ok = 0;}

    /* The previous committed receive table is the base. All ranks choose the
     * same mode and publish together, so no per-entry sequence number is needed. */
    bool delta = false;
    if(had_delta_base) {
        int ready = ok == 2 && same_geometry && !g_off_vol_censored && !g_cur_vol_censored, ready_all = 0;
        MPI_Allreduce(&ready, &ready_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        delta = ready_all != 0;
    }
    const long long reuse_leaves = std::count(dirty.begin(), dirty.end(), 0) -
                                   (dirty.empty() ? 0 : (long long)NTopleaves - (long long)g_own.size());
    if(delta) {
        MPI_Allreduce(MPI_IN_PLACE, dirty.data(), NTopleaves, MPI_UNSIGNED_CHAR, MPI_MAX, MPI_COMM_WORLD);
        long long changed = 0;
        for(int t = 0; t < NTopleaves; ++t) {
            changed += dirty[t] || g_exchange_owners[t] != DomainTask[t];
        }
        delta = changed * 4 <= NTopleaves;
    }
    long long full_send_entries = 0;

    auto send_entry = [&](const SourceReachEntry &e) {
        return !delta || dirty[e.t_leaf] || g_exchange_owners[e.u_leaf] != DomainTask[e.u_leaf];
    };
    try {
        if(ok >= 2) {
            if(!delta) {clear_receive_history();}
            const int nthr = (int)per_thread.size();
            std::vector<int> moved_destinations;
            if(same_geometry) {
                for(int u = 0; u < NTopleaves; ++u) {
                    if(g_exchange_owners[u] != DomainTask[u]) {moved_destinations.push_back(u);}
                }
            }
            auto visit_entries = [&](int tid, bool count_full, auto &&visit) {
                long long full_count = 0;
                for(const auto &e : per_thread[tid]) {
                    if(send_entry(e)) {visit(e);}
                    ++full_count;
                }
                for(size_t s = (size_t)tid; s < certs.size(); s += (size_t)nthr) {
                    auto &cert = certs[s];
                    if(!cert.reused) {continue;}
                    if(delta && !dirty[cert.leaf] && (moved_destinations.empty() || moved_destinations.size() < cert.n_entries)) {
                        for(int u : moved_destinations) {
                            const auto *begin = cert.entries.get(), *end = begin + cert.n_entries;
                            const auto *entry = std::lower_bound(begin, end, u,
                                [](const SourceReachEntry &e, int leaf) {return e.u_leaf < leaf;});
                            if(entry == end || entry->u_leaf != u) {continue;}
                            if(DomainTask[u] != ThisTask) {visit(*entry);}
                            if(count_full) {
                                if(DomainTask[u] == ThisTask) {--cert.remote_entries;}
                                else if(g_exchange_owners[u] == ThisTask) {++cert.remote_entries;}
                            }
                        }
                    } else if(cert.n_entries) {
                        size_t remote = 0;
                        for(size_t i = 0; i < cert.n_entries; ++i) {
                            const auto &e = cert.entries[i];
                            if(DomainTask[e.u_leaf] == ThisTask) {continue;}
                            ++remote;
                            if(send_entry(e)) {visit(e);}
                        }
                        if(count_full) {cert.remote_entries = remote;}
                    }
                    full_count += cert.remote_entries;
                }
                return full_count;
            };
            /* Count and scatter exact and cached entries directly into MPI buckets.
             * Logical workers own disjoint cursors even if the OpenMP team shrinks. */
            std::vector<long long> per_thr_dest((size_t)nthr * (size_t)NTask, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1) if(nthr > 1) reduction(+:full_send_entries)
#endif
            for(int tid = 0; tid < nthr; tid++) {
                long long *counts = &per_thr_dest[(size_t)tid * (size_t)NTask];
                full_send_entries += visit_entries(tid, true, [&](const SourceReachEntry &e) {
                    counts[DomainTask[e.u_leaf]]++;
                });
            }
            if(full_send_entries > SRM_MAX_ENTRIES_PER_RANK) {ok = 0;}
            long long off = 0;
            const long long entry_bytes = sizeof(SourceReachEntry);
            for(int r = 0; r < NTask && ok >= 2; r++) {
                const long long first = off;
                for(int tid = 0; tid < nthr; tid++) {
                    auto &count = per_thr_dest[(size_t)tid * (size_t)NTask + (size_t)r];
                    const long long cursor = off;
                    off += count;
                    count = cursor;
                }
                if(off * entry_bytes > INT_MAX) {ok = 0; break;}
                send_counts[r] = (int)((off - first) * entry_bytes);
                send_offsets[r] = (int)(first * entry_bytes);
            }
            if(ok >= 2) {
                size_t per_thread_live_bytes = 0;
                for(int tid = 0; tid < nthr; tid++) {
                    per_thread_live_bytes += per_thread[tid].capacity() * sizeof(SourceReachEntry);
                }
                const size_t out_bytes = (size_t)off * sizeof(SourceReachEntry);
                if(g_exchange_budget.reserved > SRM_EXCHANGE_BYTES
                   || g_exchange_budget.used > SRM_EXCHANGE_BYTES - g_exchange_budget.reserved
                   || per_thread_live_bytes > SRM_EXCHANGE_BYTES - g_exchange_budget.reserved - g_exchange_budget.used
                   || out_bytes > SRM_EXCHANGE_BYTES - g_exchange_budget.reserved - g_exchange_budget.used - per_thread_live_bytes) {
                    ok = 0;
                }
            }
            if(ok >= 2) {
                outgoing.resize((size_t)off);
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1) if(off >= 4096 && nthr > 1)
#endif
                for(int tid = 0; tid < nthr; tid++) {
                    long long *cursor = &per_thr_dest[(size_t)tid * (size_t)NTask];
                    visit_entries(tid, false, [&](const SourceReachEntry &e) {
                        outgoing[cursor[DomainTask[e.u_leaf]]++] = e;
                    });
                    std::vector<SourceReachEntry>().swap(per_thread[tid]);
                }
            }
        }
    } catch(const std::bad_alloc &) {ok = 0;}

    /* every rank agrees before any data moves: one rank that could not build its lists turns the map off everywhere; the
       same vote carries the largest count of leaves a rank left on the node bound for their fan-out */
    const int n_aborted = (int) aborted_ids.size();
    {
        int vote[2] = {ok, -n_aborted}, vote_all[2] = {0, 0};
        MPI_Allreduce(vote, vote_all, 2, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        ok_all = vote_all[0];
        if(ok_all < 2) {build_failed(ok_all, t_call); return;}
        if(vote_all[1] < 0) {MPI_Allgather(&n_aborted, 1, MPI_INT, ab_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);}
    }
    long long ab_total = 0;
    for(int r = 0; r < NTask; r++) {ab_offsets[r] = (ab_total < (long long) INT_MAX) ? (int) ab_total : INT_MAX; ab_total += ab_counts[r];}
    MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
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
    std::pmr::vector<MPI_Request> p2p_reqs(&g_exchange_budget);
    ReachBucket incoming(&g_exchange_budget);
    try {
        if(ok == 2) {
            if(recv_bytes / (long long)sizeof(SourceReachEntry) > SRM_MAX_ENTRIES_PER_RANK) {throw std::bad_alloc();}
            incoming.resize((size_t)recv_bytes / sizeof(SourceReachEntry));
            if(NTask > 128) {
                const uint64_t n_reqs = gizmo_mpi_alltoallv_p2p_req_count(send_counts.data(), recv_counts.data(), 1, MPI_COMM_WORLD);
                if(n_reqs > (uint64_t)INT_MAX) {ok = 0;}
                else if(n_reqs > 0) {p2p_reqs.resize((size_t)n_reqs);}
            }
            if(ab_total > (long long)INT_MAX) {ok = 0;}
            else if(ab_total > 0) {ab_all.resize((size_t)ab_total);}
        }
    } catch(const std::bad_alloc &) {ok = 0;}
    /* Rank-uniform vote on both build status (min ok) and exchange density (max active peers)
     * so every rank selects the exact same transport (collective vs sparse P2P). */
    int vote_in[2] = {ok, -local_active_peers}, vote_out[2] = {0, 0};
    MPI_Allreduce(vote_in, vote_out, 2, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    ok_all = vote_out[0];
    const int max_active_peers = -vote_out[1];
    if(ok_all < 2) {build_failed(ok_all, t_call); return;}
    if(ab_total > 0) {   /* rank-uniform: every rank holds the same ab_counts */
        MPI_Allgatherv(aborted_ids.data(), n_aborted, MPI_INT, ab_all.data(), ab_counts.data(), ab_offsets.data(), MPI_INT, MPI_COMM_WORLD);
        for(int t : ab_all) {
            if(t < 0 || t >= NTopleaves || g_stale[(size_t) t]) {continue;}
            /* Mark permanent fan-out exclusion on node bound without inflating g_stale_count
             * (which drives the post-density 5% refresh trigger for newly drifted/widened leaves). */
            g_stale[(size_t) t] = 1;
        }
        if(ThisTask == 0) {printf("source-reach map: %lld top leaves left on the node bound (lists to more than %lld leaves)\n", ab_total, SRM_BUILD_MAX_DESTS_PER_LEAF); fflush(stdout);}
    }

    const bool use_collective = (NTask <= 128) || (max_active_peers * 4 >= NTask);
    if(use_collective) {
        std::pmr::vector<MPI_Request>(&g_exchange_budget).swap(p2p_reqs);
        MPI_Alltoallv(outgoing.data(), send_counts.data(), send_offsets.data(), MPI_BYTE,
                      incoming.data(), recv_counts.data(), recv_offsets.data(), MPI_BYTE, MPI_COMM_WORLD);
    } else {
        gizmo_mpi_alltoallv_p2p_with_reqs(outgoing.data(), send_counts.data(), send_offsets.data(),
                                          incoming.data(), recv_counts.data(), recv_offsets.data(),
                                          1, MPI_COMM_WORLD,
                                          p2p_reqs.empty() ? NULL : p2p_reqs.data(), (int) p2p_reqs.size());
        std::pmr::vector<MPI_Request>(&g_exchange_budget).swap(p2p_reqs);
    }
    ReachBucket(&g_exchange_budget).swap(outgoing);
    try {
        replace_receive_buckets(incoming, dirty, delta);
    } catch(const std::bad_alloc &) {ok = 0;}
    MPI_Allreduce(&ok, &ok_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(ok_all < 2) {build_failed(ok_all, t_call); return;}
    if(!g_exchange_owners.empty()) {
        if(same_geometry && !std::equal(g_exchange_owners.begin(), g_exchange_owners.end(), DomainTask)) {
            ++g_snapshot_static_gen;
        }
        std::copy(DomainTask, DomainTask + NTopleaves, g_exchange_owners.begin());
        g_certificates.swap(certs);
        g_coverage_complete = std::all_of(g_certificates.begin(), g_certificates.end(),
            [](const SourceReachCertificate &cert) {return cert.members >= 0;});
        g_cache_geometry = geometry;
    }
    if(!g_map_this_tree && g_n_tree > 0) {
        /* This tree ran unmapped up to its first successful map build: commit its
         * unmapped rate to the baseline now (never on a moment refresh or failed build). */
        g_E_off_last = g_E_tree; g_n_off_last = g_n_tree; g_E_tree = 0; g_n_tree = 0;
        g_off_censored = g_cur_censored; g_cur_censored = 0;
        g_off_vol_censored = g_cur_vol_censored; g_cur_vol_censored = 0;
    }
    g_valid = 1;
    g_snapshot_spans_valid = false;
    g_reverse_built = false;
    __atomic_add_fetch(&g_stale_epoch, (uint64_t)1, __ATOMIC_RELEASE);
    g_build_gen++;
    g_split_prep_cache.valid = 0;
    g_build_hmax_gen = force_hmax_refresh_generation();
    g_e_fresh = -1; g_E_decay = 0;
    const double t_build = MPI_Wtime() - t_call;
    g_b_local = g_map_this_tree ? g_b_local + t_build : t_build;   /* every map build of this tree (moment refreshes too) */
    double build_vote[2] = {g_b_local, g_exchange_owners.empty() ? 1.0 : 0.0}, build_all[2];
    MPI_Allreduce(build_vote, build_all, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    g_B_all = build_all[0];
    if(build_all[1] > 0) {
        clear_reuse_history();
        g_recv_destinations.clear();
    } else {g_have_delta_base = true;}
    g_b_dirty = 0;
    g_map_this_tree = 1;
    if(time_split) {
        static unsigned long long builds = 0;
        static double view_ensure = 0, vote = 0, cov_reset = 0, top_walk = 0;
        static double stage_p = 0, own_lists = 0, pack_alltoallv = 0;
        static unsigned long long reuse_total = 0, dirty_total = 0, delta_builds = 0, full_builds = 0;
        static unsigned long long sent_bytes = 0, full_bytes = 0;
        ++builds;
        reuse_total += reuse_leaves;
        dirty_total += g_own.size() - (size_t)reuse_leaves;
        delta_builds += delta;
        full_builds += !delta;
        for(int count : send_counts) {sent_bytes += (unsigned long long)count;}
        full_bytes += (unsigned long long)full_send_entries * sizeof(SourceReachEntry);
        view_ensure += t_view_done - t_call;
        vote += t_vote_done - t_view_done;
        cov_reset += t_cov_done - t_vote_done;
        top_walk += t_top_done - t_cov_done;
        stage_p += t_stage_done - t_top_done;
        own_lists += t_lists_done - t_stage_done;
        pack_alltoallv += MPI_Wtime() - t_lists_done;
        if(builds == 1 || builds % 20 == 0) {
            printf("..srm_build_split builds=%llu view_ensure=%.6f vote=%.6f cov_reset=%.6f top_walk=%.6f "
                   "stage_p=%.6f own_lists=%.6f pack_alltoallv=%.6f (cumulative seconds) "
                   "reuse_leaves=%llu dirty_leaves=%llu delta_builds=%llu full_builds=%llu "
                   "sent_bytes=%llu full_bytes=%llu\n",
                   builds, view_ensure, vote, cov_reset, top_walk, stage_p, own_lists, pack_alltoallv,
                   reuse_total, dirty_total, delta_builds, full_builds, sent_bytes, full_bytes);
        }
    }
}

} /* namespace */

/* a tree build starts here, or the tree is freed: only a completed build or moment refresh re-arms the deferred build */
void source_reach_map_invalidate(void) {g_valid = 0; g_build_gen++; g_split_prep_cache.valid = 0; g_tree_ti = -1; g_t_tree0 = MPI_Wtime();}


void source_reach_map_invalidate_geometry()
{
    source_reach_map_invalidate();
    release_all();
}

void source_reach_map_light_owners_changed()
{
    for(auto &cert : g_certificates) {
        if(DomainTask[cert.leaf] != ThisTask) {
            if(g_coverage_complete) {
                for(int i = 0; i < cert.members; ++i) {g_covered[cert.inputs[i].slot] = -1.0f;}
            }
            retire_certificate(cert);
        }
    }
}


void source_reach_map_build(int usable)
{
    g_valid = 0;
    g_now_ti = -1;
    const double t_call = MPI_Wtime();
    if(g_vol_censored_release_backoff <= 0) {g_vol_censored_release_backoff = srm_release_initial();}
    const long tree_gen = force_treebuild_generation();
    if(tree_gen != g_last_tree_gen) {   /* rank-uniform: new tree topology (not a moment refresh); close the last tree's account */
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
                if(g_vol_censored_release_backoff <= 0) {g_vol_censored_release_backoff = srm_release_initial();}
                if(g_off_vol_censored && g_B_all > DMAX(2.0 * g_tb_all, 4.0)) {
                    /* the map's own cost per tree is beyond twice the tree build and several seconds, which no unmeasured
                       baseline can justify (`saved` is extrapolated from that baseline, so it has no say): release on the
                       first expensive tree, then honor the backoff if repeated envelope floods abort later probes. */
                    const int cost_thresh = (g_vol_censored_release_backoff <= srm_release_initial())
                                                ? 1
                                                : std::min(g_vol_censored_release_backoff, 16);
                    g_vol_censored_nogain_trees++;
                    if(g_vol_censored_nogain_trees >= cost_thresh) {
                        g_wanted = 0;
                        g_off_vol_censored = 0;
                        g_vol_censored_nogain_trees = 0;
                        g_vol_censored_released = 1;
                        g_E_nogain = 0.0;
                        if(ThisTask == 0) {printf("source-reach map: off (cost %g s per tree > twice the tree build %g s, unmeasured baseline)\n", g_B_all, g_tb_all); fflush(stdout);}
                    }
                } else if(!(saved > g_B_all) && !skip_once) {
                    if(g_off_vol_censored) {
                        g_vol_censored_nogain_trees++;
                        if(g_vol_censored_nogain_trees >= g_vol_censored_release_backoff) {
                            g_wanted = 0;
                            g_off_vol_censored = 0;
                            g_vol_censored_nogain_trees = 0;
                            g_vol_censored_released = 1;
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
                g_vol_censored_release_backoff = srm_release_initial();
                g_vol_censored_released = 0;
            }
        }
        g_cur_censored = 0;
        g_cur_vol_censored = 0;
        g_E_tree = 0; g_n_tree = 0; g_map_this_tree = 0;
        g_last_tree_gen = tree_gen;
    }
    g_tree_ti = All.Ti_Current; g_tree_usable = usable;
    /* Defer the map build until the first SYMMETRIC discovery (or end of hydro at this
     * All.Ti_Current): density() is ONEWAY and force_update_hmax() updates KernelRadius
     * and divVmax right after, so building pre-density would both waste a build and
     * leave most leaves marked stale before the very first SYMMETRIC corridor walk.
     * Keep the last committed exchange across tree publication and light repartitions. */
    release_all(g_wanted && g_have_delta_base);
}

static bool build_active_enough()
{
    return All.TotNumPart > 0 &&
           (long long)GlobNumForceUpdate * SRM_STALE_REFRESH_ACTIVE_INV_FRAC >= (long long)All.TotNumPart;
}

void source_reach_map_build_if_due(void)
{
    if(!g_wanted || g_tree_ti != All.Ti_Current) {return;}   /* rank-uniform */
    if(!build_active_enough()) {
        g_tree_ti = -1;
        return;
    }
    if(!g_valid) {
        const double t_srm = my_second();
        const double child0_srm = CPU_ChildCharged;
        build_now(g_tree_usable);
        cpu_charge_child(CPU_TREEBUILD, cpu_minus_children(timediff(t_srm, my_second()), child0_srm));
        return;
    }
    /* Already built at this All.Ti_Current (e.g. an earlier SYMMETRIC loop ran before density()):
     * only check for stale leaves after force_update_hmax() advances the hmax generation, so an
     * immediate cold-probe retry or repeated pre-density call neither adds a reduction nor consumes
     * the post-density refresh opportunity. Gate the second full build on >= 5% stale top leaves so
     * a tiny-N step with a few stale leaves stays on the conservative node bound instead of rescanning. */
    if(force_hmax_refresh_generation() == g_build_hmax_gen) {return;}
    const double t_srm = my_second();
    const double child0_srm = CPU_ChildCharged;
    int stale_local = __atomic_load_n(&g_stale_count, __ATOMIC_RELAXED);
    int stale_any = 0;
    MPI_Allreduce(&stale_local, &stale_any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    g_tree_ti = -1;   /* at most one stale-refresh per treebuild timestamp */
    /* Every rank normally holds the full stale set after the hmax exchange; MPI_MAX guarantees a
     * rank-uniform decision in the device-cap corner case (defensive path if built pre-density). */
    if(NTopleaves > 0 && (long long) stale_any * SRM_STALE_REFRESH_INV_FRAC >= (long long) NTopleaves) {
        build_now(g_tree_usable);
    }
    cpu_charge_child(CPU_TREEBUILD, cpu_minus_children(timediff(t_srm, my_second()), child0_srm));
}

void source_reach_map_drop(void)
{
    /* Hermite position correction invalidates the certified positions and coverage. */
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
    if(!g_map_this_tree && g_n_tree > 0) {return;}
    source_reach_map_build_if_due();
}

double source_reach_map_cold_budget(void)
{
    if(g_valid || !build_active_enough() || g_tree_ti != All.Ti_Current || g_E_nogain >= 0) {return -1.0;}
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
    g_B_all = (a[3] > 0) ? -1.0 : -a[3] * 1.0e-6;
    g_b_dirty = 0;
    /* Do not mix unmapped discoveries (e.g. after a failed stale refresh cleared g_valid) into mapped savings. */
    if(!g_map_this_tree || g_valid) {g_E_tree += DMAX(tmax - tmin, 0.0); g_n_tree++;}
    if(g_map_this_tree && g_valid) {
        /* a map decays on a long-lived tree (members past what it allowed for fall back to the node bound); once the imbalance it has
           let back exceeds what a tree build and a map build cost, the tree is rebuilt, and the map with it (rank-uniform) */
        const double e = DMAX(tmax - tmin, 0.0);
        const double q = (double) (-a[5]);
        if(g_e_fresh < 0) {g_e_fresh = e; g_q_fresh = q;}
        /* what a fresh map lets through at this call's size: the first call's imbalance, scaled up with the query count */
        const double allowed = g_e_fresh * DMAX(1.0, q / DMAX(1.0, g_q_fresh));
        g_E_decay += DMAX(e - allowed, 0.0);
        const double rebuild_cost = tb + DMAX(g_B_all, 0.0);
        if(g_E_decay > rebuild_cost && !TreeReconstructFlag) {
            TreeReconstructFlag = 1;
            if(ThisTask == 0) {printf("source-reach map: tree rebuild requested (map decay %g s > tree + map build %g s)\n", g_E_decay, rebuild_cost); fflush(stdout);}
            g_E_decay = 0;
        }
    }
    if(a[SOURCE_REACH_GATE_STOPPED] < 0) {
        g_cur_censored = 1;
        if(a[SOURCE_REACH_GATE_STOPPED] <= -2) {
            g_cur_vol_censored = 1;
            /* When a cold volume-abort fires, build_if_due() immediately builds the map on this
             * same tree (setting g_map_this_tree = 1), bypassing the unmapped tree-close path.
             * Set g_off_vol_censored here so subsequent mapped trees never drop g_wanted using
             * this truncated (or zero) unmapped baseline until an uncensored off-rate exists.
             * Increase the delay after another volume-aborted probe to avoid repeatedly rebuilding the map. */
            if(g_vol_censored_release_backoff <= 0) {g_vol_censored_release_backoff = srm_release_initial();}
            if(g_vol_censored_released && g_vol_censored_release_backoff < srm_release_max()) {
                g_vol_censored_release_backoff = std::min(srm_release_max(), g_vol_censored_release_backoff * srm_release_factor());
            }
            g_vol_censored_released = 0;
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
    const auto &bucket = receive_bucket(own.leaf);
    const auto e = std::lower_bound(bucket.begin(), bucket.end(), leaf,
        [](const SourceReachEntry &entry, int source) {return entry.t_leaf < source;});
    if(e == bucket.end() || e->t_leaf != leaf) {return 0;}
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
    /* Without the host view the threaded per-leaf pass below reads the node arrays: lease them here. */
    if(!hv && !gpu_gravity_tree_ensure_host_aos("source_reach_map_split_prep")) {return;}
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
        const unsigned char fb = (g_stale[leaf] || !(rp.widen <= (double) g_widen_allowed[leaf]) ||
                                  !(rp.growth <= (double) g_growth_allowed[leaf])) ? (unsigned char) 1 : (unsigned char) 0;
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
        if((long long) prep.fallback_leaves.size() > SOURCE_REACH_SPLIT_MAX_LINEAR_WORK) {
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
    g_reverse_built = false;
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

/* Entries are already sorted by remote Peano leaf. Cluster contiguous ranges
 * in that order and retain the original entry predicate at the bottom. Covers
 * live in unwrapped coordinates. Taking the periodic image of their union
 * also covers children that cross a seam, including covers wider than a box. */
static void source_reach_build_reverse_index(const SourceReachSplitPrep &prep)
{
    g_reverse_built = true;
    g_reverse_spans.clear(); g_reverse_l1.clear(); g_reverse_l2.clear();
#if !(defined(BOX_SHEARING) && BOX_SHEARING > 1)
    constexpr int fanout = SOURCE_REACH_FB_CLUSTER_FANOUT;
    size_t bytes = 0, nspan = 0, nl1 = 0, nl2 = 0;
    auto groups = [](long long n) {return (n + fanout - 1) / fanout;};
    try {
        for(const auto &own : g_own) {
            const auto n = own.recv_end - own.recv_first;
            if(n <= SOURCE_REACH_SPLIT_MAX_LINEAR_WORK) {continue;}
            const size_t a = groups(n), b = groups(a);
            const size_t extra = sizeof(SourceReachReverseSpan) + (a + b) * sizeof(SourceReachFallbackCluster);
            if(extra > SRM_REVERSE_COVER_BYTES - bytes) {break;}
            bytes += extra;
            ++nspan; nl1 += a; nl2 += b;
        }
        if(nspan == 0) {return;}
        /* Release previous capacities before growing to keep the peak bounded. */
        if(nspan > g_reverse_spans.capacity() || nl1 > g_reverse_l1.capacity() || nl2 > g_reverse_l2.capacity()) {
            std::vector<SourceReachReverseSpan>().swap(g_reverse_spans);
            std::vector<SourceReachFallbackCluster>().swap(g_reverse_l1);
            std::vector<SourceReachFallbackCluster>().swap(g_reverse_l2);
            g_reverse_spans.reserve(nspan); g_reverse_l1.reserve(nl1); g_reverse_l2.reserve(nl2);
        }
        auto entry_bounds = [&](int i, int d, double &lo, double &hi) {
            const auto &e = g_snapshot_recv[i];
            const auto &rp = prep.remote[e.t_leaf];
            double reach = -1.0;
            for(int t = 0; t < 6; ++t) {
                if(prep.type_mask & (1u << t)) {reach = std::max(reach, (double)e.reach[t]);}
            }
            const double grown = grown_radius(reach, rp.growth);
            if(reach < 0.0 || rp.fallback || !(rp.node_h > 0.0)) {
                lo = hi = rp.center[d];
            } else if(!(grown >= 0.0)) {
                lo = rp.center[d] - (rp.half_len + rp.node_h);
                hi = rp.center[d] + (rp.half_len + rp.node_h);
            } else {
                const double center = rp.center[d] + 0.5 * ((double)e.lo[d] + (double)e.hi[d]);
                double half = 0.5 * ((double)e.hi[d] - (double)e.lo[d]) + rp.widen;
                half += 1.e-12 * (fabs(rp.center[d]) + half);
                const double expanded = half + prep.j_reach_scale * grown;
                lo = center - expanded;
                hi = center + expanded;
            }
        };
        auto add_cover = [](auto &level, int first, int count, auto bounds) {
            SourceReachFallbackCluster c{};
            c.first = first;
            c.count = count;
            for(int d = 0; d < 3; ++d) {
                double lo = INFINITY, hi = -INFINITY;
                for(int k = first; k < first + count; ++k) {
                    double a, b;
                    bounds(k, d, a, b);
                    if(!std::isfinite(a) || !std::isfinite(b) || a > b) {
                        /* An unbounded child opens this entire cover. */
                        c.half_ext[0] = -1.0;
                        level.push_back(c);
                        return;
                    }
                    lo = std::min(lo, a);
                    hi = std::max(hi, b);
                }
                c.center[d] = lo + 0.5 * (hi - lo);
                const double half = std::max(c.center[d] - lo, hi - c.center[d]);
                c.half_ext[d] = nextafter(half + 1.e-12 * (fabs(lo) + fabs(hi) + half), INFINITY);
            }
            level.push_back(c);
        };
        auto child_bounds = [&](int i, int d, double &lo, double &hi) {
            const auto &c = g_reverse_l1[i];
            lo = c.half_ext[0] < 0.0 ? -INFINITY : c.center[d] - c.half_ext[d];
            hi = c.half_ext[0] < 0.0 ? INFINITY : c.center[d] + c.half_ext[d];
        };
        for(size_t slot = 0; slot < g_own.size() && g_reverse_spans.size() < nspan; ++slot) {
            const auto &own = g_own[slot];
            if(own.recv_end - own.recv_first <= SOURCE_REACH_SPLIT_MAX_LINEAR_WORK) {continue;}
            const int low = (int)g_reverse_l1.size(), high = (int)g_reverse_l2.size();
            for(int i = (int)own.recv_first; i < own.recv_end; i += fanout) {
                add_cover(g_reverse_l1, i, (int)std::min<long long>(fanout, own.recv_end - i), entry_bounds);
            }
            const int end = (int)g_reverse_l1.size();
            for(int i = low; i < end; i += fanout) {
                add_cover(g_reverse_l2, i, std::min(fanout, end - i), child_bounds);
            }
            g_reverse_spans.push_back({(int)slot, high, (int)g_reverse_l2.size() - high});
        }
    } catch(const std::bad_alloc &) {
        g_reverse_spans.clear(); g_reverse_l1.clear(); g_reverse_l2.clear();
    }
#else
    (void)prep;
#endif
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
    /* The existing GPU consumer uploads contiguous ranges. Materialize this
     * compatibility view only when that consumer asks, and reuse it while the
     * bucket contents are unchanged. Host discovery uses the buckets directly. */
    const size_t requested[] = {
        g_recv_entries * sizeof(SourceReachEntry),
        g_top_walk.size() * sizeof(TopTreeWalkNode),
        g_own.size() * sizeof(OwnLeaf),
        g_leaf_to_own_slot.size() * sizeof(int),
        prep.remote.size() * sizeof(SourceReachRemoteLeafPrep),
        prep.fallback_leaves.size() * sizeof(int),
        prep.fb_l1.size() * sizeof(SourceReachFallbackCluster),
        prep.fb_l2.size() * sizeof(SourceReachFallbackCluster)
    };
    const size_t previous_reservation = g_exchange_budget.reserved;
    size_t reservation = SRM_CACHE_BYTES + 2 * SRM_REVERSE_COVER_BYTES; /* host and device */
    for(size_t i = 0; i < std::size(requested); ++i) {
        reservation += std::max(requested[i], g_snapshot_mirror_capacity[i]);
    }
    if(g_exchange_budget.used + reservation > SRM_EXCHANGE_BYTES) {return 0;}
    g_exchange_budget.reserved = reservation;
    if(!g_snapshot_recv_valid) {
        try {
            g_snapshot_recv.reserve(g_recv_entries);
            for(const auto &own : g_own) {
                const auto &bucket = receive_bucket(own.leaf);
                g_snapshot_recv.insert(g_snapshot_recv.end(), bucket.begin(), bucket.end());
            }
            g_snapshot_recv_valid = true;
        } catch(const std::bad_alloc &) {
            ReachBucket(&g_exchange_budget).swap(g_snapshot_recv);
            g_exchange_budget.reserved = previous_reservation;
            return 0;
        }
    }
    for(size_t i = 0; i < std::size(requested); ++i) {
        g_snapshot_mirror_capacity[i] = std::max(requested[i], g_snapshot_mirror_capacity[i]);
    }
    if(!g_snapshot_spans_valid) {
        long long offset = 0;
        for(auto &own : g_own) {
            own.recv_first = offset;
            offset += receive_bucket(own.leaf).size();
            own.recv_end = offset;
        }
        g_snapshot_spans_valid = true;
    }
    out->top_walk = reinterpret_cast<const SourceReachDeviceSnapshot::TopWalkNode *>(g_top_walk.data());
    out->n_top_walk = (int) g_top_walk.size();
    out->own = reinterpret_cast<const SourceReachDeviceSnapshot::OwnLeaf *>(g_own.data());
    out->n_own = (int) g_own.size();
    out->leaf_to_own_slot = g_leaf_to_own_slot.data();
    out->n_leaf_to_own_slot = (int) g_leaf_to_own_slot.size();
    out->recv = reinterpret_cast<const SourceReachDeviceSnapshot::ReachEntry *>(g_snapshot_recv.data());
    out->n_recv = (int64_t) g_snapshot_recv.size();
    if(!g_reverse_built) {source_reach_build_reverse_index(prep);}
    out->reverse_spans = g_reverse_spans.data();
    out->reverse_l1 = g_reverse_l1.data();
    out->reverse_l2 = g_reverse_l2.data();
    out->n_reverse_spans = (int)g_reverse_spans.size();
    out->n_reverse_l1 = (int)g_reverse_l1.size();
    out->n_reverse_l2 = (int)g_reverse_l2.size();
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
    out->build_gen = g_snapshot_static_gen;
    out->stale_epoch = __atomic_load_n(&g_stale_epoch, __ATOMIC_ACQUIRE);
    out->bound_epoch = mode_b_tree_bound_epoch();
    out->ti_now = All.Ti_Current;
    out->type_mask = type_mask;
    out->j_reach_scale = j_reach_scale;
    return 1;
}

long long source_reach_map_own_recv_count(int query_leaf)
{
    if(query_leaf < 0 || query_leaf >= (int) g_own.size()) {return 0;}
    const OwnLeaf &own = g_own[(size_t) query_leaf];
    return (long long)receive_bucket(own.leaf).size();
}

void source_reach_map_collect_j_side(const SourceReachSplitPrep &prep, int query_leaf, const double pos[3],
                                     std::vector<int> &out_leaves)
{
    if(!prep.valid || query_leaf < 0 || query_leaf >= (int) g_own.size()) {return;}
    const OwnLeaf &own = g_own[(size_t) query_leaf];
    for(const auto &e : receive_bucket(own.leaf)) {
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
    if(__atomic_exchange_n(&g_stale[leaf], (unsigned char) 1, __ATOMIC_RELAXED) == 0) {
        __atomic_fetch_add(&g_stale_count, 1, __ATOMIC_RELAXED);
        __atomic_add_fetch(&g_stale_epoch, (uint64_t) 1, __ATOMIC_RELEASE);
        return 1;
    }
    return 0;
}

int source_reach_map_is_stale(int leaf)
{
    return (leaf >= 0 && leaf < (int) g_stale.size()) ? (int) __atomic_load_n(&g_stale[leaf], __ATOMIC_RELAXED) : 0;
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
    if(i != j) {g_coverage_complete = false;}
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

void source_reach_map_release() {release_all();}
