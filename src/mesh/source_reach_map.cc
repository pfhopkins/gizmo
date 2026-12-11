/* Source-reach map: exact routing of SYMMETRIC queries to remote top leaves (see source_reach_map.h). */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <new>
#include <algorithm>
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
std::vector<float> g_top_enclose;                        /* per top-level node: half side of a cube on its centre holding every leaf below at the build */
std::vector<SourceReachEntry> g_recv;                   /* lists for this rank's leaves U, sorted by (U, T) */
std::vector<float> g_covered;                            /* per particle slot: its radius at the build, rounded down; -1 = not a member then */
std::vector<OwnLeaf> g_own;                              /* sorted by leaf */
std::vector<int> g_leaf_to_own_slot;                     /* O(1) map leaf -> index in g_own (-1 if not owned) */
const ModeBTopleafMap *g_map = nullptr;
integertime g_now_ti = -1;
double g_now_drift = 0.0;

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

/* Every other rank's top leaf whose cube meets the box (centre c, half widths hw) widened by R: f(leaf, node).  Walks
 * the replicated top-level tree only, never below a top leaf. */
template <class F>
void for_remote_leaves_near(const double c[3], const double hw[3], double R, F &&f)
{
    const int base = All.TreeNodeIndexBase;
    int no = base;
    while(no >= 0) {
        const struct NODE *nop = &Nodes[no];
        /* not the node's own length: a leaf the owner grew need not lie inside this rank's copy of its ancestors */
        const double h = (double) g_top_enclose[no - base];
        const int near = gx_extended_overlap_wrap_and_test((double) nop->center[0] - c[0], (double) nop->center[1] - c[1],
                                                           (double) nop->center[2] - c[2], h + hw[0], h + hw[1], h + hw[2], R);
        const int leaf = g_map->topleaf_of(no, base);
        if(leaf >= 0) {
            if(near && DomainTask[leaf] != ThisTask) {f(leaf, no);}
            no = nop->u.d.sibling;
        } else {
            no = near ? nop->u.d.nextnode : nop->u.d.sibling;
        }
    }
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
    double tc[3] = {0.0, 0.0, 0.0};
    double th = 0.0;
    double reach_max = 0.0;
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
        gx_extended_wrapped_separation(wi.uc[0] - ld.bc[o][0], wi.uc[1] - ld.bc[o][1], wi.uc[2] - ld.bc[o][2],
                                       ld.bhw[o][0] + wi.uh, &gs[0], &gs[1], &gs[2]);
        double gmax = 0;
        for(int k = 0; k < 3; k++) {gmax = DMAX(gmax, gs[k] - ld.bhw[o][k]);}
        const double glim = gmax * (1.0 - 1.0e-9) - wi.uh;
        if(ld.max_test[o] < glim) {continue;}
        const size_t n_oct = om.size();
        for(size_t ii = 0; ii < n_oct; ii++) {
            const SourceReachMember &m = om[ii];
            if(m.test < glim) {break;}
            if(!gx_extended_overlap_wrap_and_test(wi.uc[0] - m.pos[0], wi.uc[1] - m.pos[1], wi.uc[2] - m.pos[2],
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

/* Build this rank's lists for its own leaves T.  Returns 0 on success; 1 if a member's reach cannot be bounded or an
 * allocation failed; 2 if a member is not at the current time (a moment refresh mid-step: the next tree build can succeed). */
int build_own_lists(std::vector<std::vector<SourceReachEntry>> &per_thread)
{
    const int tree_slots = All.TreeParticleSlots, local_end = All.TreeNodeIndexBase + MaxNodes;
    const int n_own = (int) g_own.size();
    /* Strict per-batch member budget (~1M members ~ 72 MB peak temp storage across all threads):
     *   0. Count exact per-leaf members in parallel (read-only walk, zero allocation) so batches
     *      stay strictly bounded even under extreme inhomogeneous collapse.
     *   1. Normal leaves (nm <= kMaxBatchMembers) are packed into exact batches with total members
     *      <= kMaxBatchMembers: Phase 1 builds 8 sorted octants per leaf in parallel; Phase 2 streams
     *      (t, u) candidate pairs in chunks of at most kMaxWorkItems (~10 MB) and evaluates each chunk
     *      in parallel with O(1) per-octant culling.
     *   2. Any single oversized leaf (nm > kMaxBatchMembers) is streamed in <= kMaxBatchMembers
     *      member chunks, evaluated in parallel per chunk, and merged in double precision per u_leaf
     *      before emitting identical SourceReachEntry bounds. */
    const size_t kMaxBatchMembers = 1u << 20;
    const size_t kMaxWorkItems    = 1u << 18;   /* <= 262,144 candidate pairs (~10 MB) per Phase-2 chunk */

    int failed = 0, behind = 0;
    std::vector<size_t> leaf_nm;
    try {
        leaf_nm.assign((size_t) n_own, 0);
    } catch(...) {
        return 1;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for(int s = 0; s < n_own; s++) {
        const int t_node = DomainNodeIndex[g_own[s].leaf];
        const int stop = Nodes[t_node].u.d.sibling;
        int p = Nodes[t_node].u.d.nextnode;
        size_t cnt = 0;
        while(p >= 0 && p != stop) {
            if(p < tree_slots) {
                if(Father[p] >= 0 && P[p].Mass > 0) {cnt++;}
                p = Nextnode[p];
            } else if(p >= All.TreeNodeIndexBase && p < local_end) {
                p = Nodes[p].u.d.nextnode;
            } else {
                break;
            }
        }
        leaf_nm[(size_t) s] = cnt;
    }

    int s_cursor = 0;
    while(s_cursor < n_own && !failed && !behind) {
        if(leaf_nm[(size_t) s_cursor] == 0) {s_cursor++; continue;}

        /* Oversized single leaf: stream in <= kMaxBatchMembers chunks and merge bounds per u_leaf. */
        if(leaf_nm[(size_t) s_cursor] > kMaxBatchMembers) {
            const int s = s_cursor++;
            const int t = g_own[s].leaf, t_node = DomainNodeIndex[t];
            const double widen = (double) g_widen_allowed[t], growth = (double) g_growth_allowed[t];
            const double tc[3] = {(double) Nodes[t_node].center[0], (double) Nodes[t_node].center[1], (double) Nodes[t_node].center[2]};
            const double th = 0.5 * (double) Nodes[t_node].len, thw[3] = {th, th, th};
            const int stop = Nodes[t_node].u.d.sibling;
            int p = Nodes[t_node].u.d.nextnode;

            std::vector<int> u_slot;
            std::vector<SourceReachDoubleAccum> merged;
            try {
                u_slot.assign((size_t) (NTopleaves > 0 ? NTopleaves : 1), -1);
            } catch(...) {
                failed = 1;
                break;
            }

            int nonfinite = 0;
            while(p >= 0 && p != stop && !failed && !behind) {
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
                        if(p < tree_slots) {
                            if(Father[p] >= 0 && P[p].Mass > 0) {
                                if(P[p].Ti_current != All.Ti_Current) {behind = 1;}
                                const double h = SOURCE_REACH_RADIUS_MARGIN * force_hmax_per_type_particle_radius(p);
                                g_covered[p] = float_at_or_below(h);
                                const double g = grown_radius(h, growth);
                                const double test = g_scale_max * g + widen;
                                if(!(g >= 0) || !std::isfinite(test)) {failed = 1; nonfinite = 1;}
                                SourceReachMember mem;
                                mem.pos[0] = (double) P[p].Pos[0];
                                mem.pos[1] = (double) P[p].Pos[1];
                                mem.pos[2] = (double) P[p].Pos[2];
                                mem.off[0] = mem.pos[0] - tc[0];
                                mem.off[1] = mem.pos[1] - tc[1];
                                mem.off[2] = mem.pos[2] - tc[2];
                                NEAREST_XYZ(mem.off[0], mem.off[1], mem.off[2], 1);
                                mem.reach = h;
                                mem.test  = test;
                                mem.type  = (int) P[p].Type;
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
                            p = Nextnode[p];
                        } else if(p >= All.TreeNodeIndexBase && p < local_end) {
                            p = Nodes[p].u.d.nextnode;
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
                std::vector<std::vector<SourceReachDoubleAccum>> chunk_thr;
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
                    chunk_thr.resize(per_thread.size());
                } catch(...) {
                    failed = 1;
                    break;
                }

                auto flush_chunk_work = [&]() {
                    const long long n_work = (long long) chunk_work.size();
                    if(n_work == 0 || failed) {chunk_work.clear(); return;}
                    for(auto &ct : chunk_thr) {ct.clear();}
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) reduction(|:failed)
#endif
                    for(long long wi_idx = 0; wi_idx < n_work; wi_idx++) {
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
                                cout.push_back(acc);
                            }
                        } catch(...) {failed = 1;}
                    }
                    chunk_work.clear();
                    if(failed) {return;}
                    try {
                        for(const auto &ct : chunk_thr) {
                            for(const auto &acc : ct) {
                                int slot = u_slot[(size_t) acc.u_leaf];
                                if(slot < 0) {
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
                        }
                    } catch(...) {
                        failed = 1;
                    }
                };

                try {
                    for_remote_leaves_near(tc, thw, chunk_reach_max, [&](int u, int u_node) {
                        if(failed) {return;}
                        SourceReachWorkItem wi;
                        wi.batch_leaf = 0;
                        wi.u_leaf     = u;
                        wi.uc[0] = (double) Nodes[u_node].center[0];
                        wi.uc[1] = (double) Nodes[u_node].center[1];
                        wi.uc[2] = (double) Nodes[u_node].center[2];
                        wi.uh = 0.5 * (double) Nodes[u_node].len;
                        chunk_work.push_back(wi);
                        if(chunk_work.size() >= kMaxWorkItems) {flush_chunk_work();}
                    });
                } catch(...) {
                    failed = 1;
                    break;
                }
                flush_chunk_work();
                if(failed) {break;}
            }
            if(!failed && !behind && !nonfinite) {
                try {
                    for(auto &acc : merged) {
                        per_thread[0].push_back(finalize_source_reach_entry(t, acc.u_leaf, acc.lo, acc.hi, acc.rr));
                    }
                } catch(...) {
                    failed = 1;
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
        try {
            batch_leaves.resize((size_t) nb);
        } catch(...) {
            failed = 1;
            break;
        }

        /* Phase 1: gather members into 8 sorted octants per leaf. */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) reduction(|:failed, behind)
#endif
        for(int b = 0; b < nb; b++) {
            try {   /* an exception may not leave the parallel region: a failed allocation turns the map off */
                const int s = s_start + b;
                if(leaf_nm[(size_t) s] == 0) {continue;}
                OwnLeaf &own = g_own[s];
                SourceReachLeafBatch &ld = batch_leaves[b];
                const int t = own.leaf, t_node = DomainNodeIndex[t];
                ld.t_leaf = t;
                const double widen = (double) g_widen_allowed[t], growth = (double) g_growth_allowed[t];
                const double tc[3] = {(double) Nodes[t_node].center[0], (double) Nodes[t_node].center[1], (double) Nodes[t_node].center[2]};
                const double th = 0.5 * (double) Nodes[t_node].len;
                ld.tc[0] = tc[0]; ld.tc[1] = tc[1]; ld.tc[2] = tc[2];
                ld.th = th;
                double blo[8][3], bhi[8][3];
                for(int o = 0; o < 8; o++) {
                    ld.max_test[o] = -1.0;
                    for(int k = 0; k < 3; k++) {blo[o][k] = INFINITY; bhi[o][k] = -INFINITY;}
                }
                double t_reach_max = 0;
                int nm = 0, nonfinite = 0;
                const int stop = Nodes[t_node].u.d.sibling;
                int p = Nodes[t_node].u.d.nextnode;
                while(p >= 0 && p != stop) {
                    if(p < tree_slots) {
                        if(Father[p] >= 0 && P[p].Mass > 0) {
                            if(P[p].Ti_current != All.Ti_Current) {behind = 1;}
                            const double h = SOURCE_REACH_RADIUS_MARGIN * force_hmax_per_type_particle_radius(p);
                            g_covered[p] = float_at_or_below(h);
                            const double g = grown_radius(h, growth);
                            const double test = g_scale_max * g + widen;
                            if(!(g >= 0) || !std::isfinite(test)) {failed = 1; nonfinite = 1;}
                            SourceReachMember mem;
                            mem.pos[0] = (double) P[p].Pos[0];
                            mem.pos[1] = (double) P[p].Pos[1];
                            mem.pos[2] = (double) P[p].Pos[2];
                            mem.off[0] = mem.pos[0] - tc[0];
                            mem.off[1] = mem.pos[1] - tc[1];
                            mem.off[2] = mem.pos[2] - tc[2];
                            NEAREST_XYZ(mem.off[0], mem.off[1], mem.off[2], 1);
                            mem.reach = h;
                            mem.test  = test;
                            mem.type  = (int) P[p].Type;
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
                        p = Nextnode[p];
                    } else if(p >= All.TreeNodeIndexBase && p < local_end) {
                        p = Nodes[p].u.d.nextnode;
                    } else {
                        break;   /* an own leaf holds only local nodes and particles */
                    }
                }
                if(nm == 0 || nonfinite) {
                    for(int o = 0; o < 8; o++) {std::vector<SourceReachMember>().swap(ld.oct[o]);}
                    ld.t_leaf = -1;
                    continue;
                }
                ld.reach_max = t_reach_max;
                for(int o = 0; o < 8; o++) {
                    if(ld.oct[o].empty()) {continue;}
                    for(int k = 0; k < 3; k++) {
                        ld.bc[o][k]  = tc[k] + 0.5 * (blo[o][k] + bhi[o][k]);
                        ld.bhw[o][k] = 0.5 * (bhi[o][k] - blo[o][k]);
                    }
                    std::sort(ld.oct[o].begin(), ld.oct[o].end(),
                              [](const SourceReachMember &a, const SourceReachMember &b) {return a.test > b.test;});
                }
            } catch(...) {failed = 1;}
        }

        if(failed || behind) {break;}

        /* Phase 2: stream candidate (leaf, remote_leaf) pairs in bounded <= kMaxWorkItems chunks
         * (<= ~10 MB) and evaluate each chunk in parallel with O(1) 8-octant culling. */
        std::vector<SourceReachWorkItem> batch_work;
        auto flush_batch_work = [&]() {
            const long long n_work = (long long) batch_work.size();
            if(n_work == 0 || failed) {batch_work.clear(); return;}
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) reduction(|:failed)
#endif
            for(long long wi_idx = 0; wi_idx < n_work; wi_idx++) {
                try {
#ifdef _OPENMP
                    std::vector<SourceReachEntry> &out = per_thread[omp_get_thread_num()];
#else
                    std::vector<SourceReachEntry> &out = per_thread[0];
#endif
                    const SourceReachWorkItem &wi = batch_work[(size_t) wi_idx];
                    const SourceReachLeafBatch &ld = batch_leaves[(size_t) wi.batch_leaf];
                    double lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
                    double rr[6] = {-1, -1, -1, -1, -1, -1};
                    if(!eval_leaf_octants_against_remote(ld, wi, lo, hi, rr)) {continue;}
                    out.push_back(finalize_source_reach_entry(ld.t_leaf, wi.u_leaf, lo, hi, rr));
                } catch(...) {failed = 1;}
            }
            batch_work.clear();
        };

        try {
            for(int b = 0; b < nb && !failed; b++) {
                const SourceReachLeafBatch &ld = batch_leaves[(size_t) b];
                if(ld.t_leaf < 0) {continue;}
                const double thw[3] = {ld.th, ld.th, ld.th};
                for_remote_leaves_near(ld.tc, thw, ld.reach_max, [&](int u, int u_node) {
                    if(failed) {return;}
                    SourceReachWorkItem wi;
                    wi.batch_leaf = b;
                    wi.u_leaf     = u;
                    wi.uc[0] = (double) Nodes[u_node].center[0];
                    wi.uc[1] = (double) Nodes[u_node].center[1];
                    wi.uc[2] = (double) Nodes[u_node].center[2];
                    wi.uh = 0.5 * (double) Nodes[u_node].len;
                    batch_work.push_back(wi);
                    if(batch_work.size() >= kMaxWorkItems) {flush_batch_work();}
                });
            }
        } catch(...) {
            failed = 1;
            break;
        }
        flush_batch_work();
    }
    return failed ? 1 : (behind ? 2 : 0);
}

inline bool by_u_then_t(const SourceReachEntry &a, const SourceReachEntry &b) {return a.u_leaf < b.u_leaf || (a.u_leaf == b.u_leaf && a.t_leaf < b.t_leaf);}

void release_all(void)
{
    g_valid = 0;
    g_build_hmax_gen = -1;
    __atomic_store_n(&g_stale_count, 0, __ATOMIC_RELAXED);
    std::vector<SourceReachEntry>().swap(g_recv);
    std::vector<OwnLeaf>().swap(g_own);
    std::vector<int>().swap(g_leaf_to_own_slot);
    std::vector<float>().swap(g_covered);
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
void build_failed(int vote, double t_call)
{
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
void build_now(int usable)
{
    g_valid = 0;
    g_now_ti = -1;
    const double t_call = MPI_Wtime();
    /* each vote: 2 = go on, 1 = not possible on this tree, 0 = failed (build_failed); MPI_MIN takes the worst */
    int ok = (usable && NTopleaves > 0 && All.TreeNodeIndexBase > 0 && Nodes != NULL && Nextnode != NULL) ? 2 : 1;
    if(NTask <= 1) {ok = 0;}   /* no other rank to route to */
#if defined(BOX_SHEARING) && (BOX_SHEARING > 1)
    ok = 0;   /* the shear offset moves the radial wrap over the tree's lifetime, which no particle motion bound covers: node bound */
#endif
    int ok_all = 0;
    MPI_Allreduce(&ok, &ok_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(ok_all < 2) {build_failed(ok_all, t_call); return;}

    tree_lifetime_ensure();   /* collective, rank-uniform here: run before any fallible local setup */
    g_build_ti = All.Ti_Current;
    g_lifetime_drift = tree_lifetime_drift();
    g_scale_max = gizmo_ghost_safety_factor() * gizmo_ghost_safety_factor();
    std::vector<int> send_counts, recv_counts, send_offsets, recv_offsets;
    std::vector<SourceReachEntry> outgoing;
    try {
        g_map = &mode_b_topleaf_map_current();
        send_counts.assign(NTask, 0);
        recv_counts.assign(NTask, 0);
        send_offsets.assign(NTask, 0);
        recv_offsets.assign(NTask, 0);
        g_widen_allowed.assign(NTopleaves, 0.0f);
        g_growth_allowed.assign(NTopleaves, 0.0f);
        g_stale.assign(NTopleaves, 0);
        __atomic_store_n(&g_stale_count, 0, __ATOMIC_RELAXED);
        const int n_cov = (All.TreeParticleSlots > 0) ? All.TreeParticleSlots : 0;
        g_covered.resize((size_t) n_cov);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_cov >= 8192)
#endif
        for(int i = 0; i < n_cov; i++) {g_covered[(size_t) i] = -1.0f;}
        g_own.clear();
        g_leaf_to_own_slot.resize((size_t) NTopleaves);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(NTopleaves >= 4096)
#endif
        for(int t = 0; t < NTopleaves; t++) {
            g_leaf_to_own_slot[(size_t) t] = -1;
            const int no = DomainNodeIndex[t];
            /* top-leaf moment exchange syncs vmax/divVmax at build/refresh, force_update_hmax
               exchanges raised top-leaf divVmax before hydro, and vmax is not raised until
               post-hydro kicks; every rank rounds each leaf's bounds down to the same allowance
               the owner's lists were tested with (or less) */
            /* Cap per-leaf drift allowances to a local multiple of each leaf's own scale.
             * Nodes[no].len, Extnodes[no].vmax/divVmax, and g_lifetime_drift are replicated at
             * top-leaf flush (any local excess before flush only makes the owner's cap slightly
             * more conservative in source_reach_map_verdict(), which already marks the leaf stale). */
            const double raw_widen  = TREE_NODE_WIDENING_DELTA((double) Extnodes[no].vmax, g_lifetime_drift);
            const double raw_growth = (double) Extnodes[no].divVmax * g_lifetime_drift;
            const double max_widen  = SOURCE_REACH_MAX_WIDEN_LEAF_MULT * (double) Nodes[no].len;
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
                OwnLeaf own; own.leaf = t; own.half_len = float_at_or_below(0.5 * (double) Nodes[no].len);
                own.recv_first = own.recv_end = 0;
                g_own.push_back(own);
                g_leaf_to_own_slot[(size_t) t] = s;
            }
        }
        /* pruning sizes of the replicated top-level tree, from the leaves up (children sit above their father in Nodes) */
        const int base = All.TreeNodeIndexBase;
        g_top_enclose.assign(NTopnodes, 0.0f);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(NTopnodes >= 8192)
#endif
        for(int k = 0; k < NTopnodes; k++) {g_top_enclose[k] = float_at_or_above(0.5 * (double) Nodes[base + k].len);}
        for(int k = NTopnodes - 1; k >= 1; k--) {
            const int f = Nodes[base + k].u.d.father - base;
            if(f < 0 || f >= NTopnodes) {continue;}
            double d = 0;
            for(int c = 0; c < 3; c++) {d = DMAX(d, fabs((double) Nodes[base + k].center[c] - (double) Nodes[base + f].center[c]));}
            const double need = d + (double) g_top_enclose[k];
            if(need > (double) g_top_enclose[f]) {g_top_enclose[f] = float_at_or_above(need);}
        }
#ifdef _OPENMP
        std::vector<std::vector<SourceReachEntry>> per_thread(omp_get_max_threads());
#else
        std::vector<std::vector<SourceReachEntry>> per_thread(1);
#endif
        const int lists = build_own_lists(per_thread);
        if(lists == 1) {ok = 0;} else if(lists == 2 && ok > 1) {ok = 1;}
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
    } catch(const std::bad_alloc &) {ok = 0;}

    /* every rank agrees before any data moves: one rank that could not build its lists turns the map off everywhere */
    MPI_Allreduce(&ok, &ok_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(ok_all < 2) {build_failed(ok_all, t_call); return;}
    MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    long long recv_bytes = 0;
    for(int r = 0; r < NTask; r++) {
        recv_offsets[r] = (int) recv_bytes;
        recv_bytes += recv_counts[r];
        if(recv_bytes > (long long) INT_MAX) {ok = 0; break;}
    }
    std::vector<MPI_Request> p2p_reqs;
    try {
        if(ok) {
            g_recv.resize((size_t) (recv_bytes / (long long) sizeof(SourceReachEntry)));
            const uint64_t n_reqs = gizmo_mpi_alltoallv_p2p_req_count(send_counts.data(), recv_counts.data(), 1, MPI_COMM_WORLD);
            if(n_reqs > (uint64_t) INT_MAX) {ok = 0;}
            else if(n_reqs > 0) {p2p_reqs.resize((size_t) n_reqs);}
        }
    } catch(const std::bad_alloc &) {ok = 0;}
    MPI_Allreduce(&ok, &ok_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(ok_all < 2) {build_failed(ok_all, t_call); return;}
    gizmo_mpi_alltoallv_p2p_with_reqs(outgoing.data(), send_counts.data(), send_offsets.data(),
                                      g_recv.data(), recv_counts.data(), recv_offsets.data(),
                                      1, MPI_COMM_WORLD,
                                      p2p_reqs.empty() ? NULL : p2p_reqs.data(), (int) p2p_reqs.size());
    std::vector<MPI_Request>().swap(p2p_reqs);
    std::vector<SourceReachEntry>().swap(outgoing);
    {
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
                    std::vector<long long> thr_cnt((size_t) nthr_b * (size_t) n_own, 0);
                    std::vector<long long> thr_cur((size_t) nthr_b * (size_t) n_own, 0);
                    int resize_oom = 0;
#pragma omp parallel num_threads(nthr_b)
                    {
                        const int tid = omp_get_thread_num();
                        const int team_n = omp_get_num_threads();
                        const size_t i0 = (n_recv * (size_t) tid) / (size_t) team_n;
                        const size_t i1 = (n_recv * (size_t) (tid + 1)) / (size_t) team_n;
                        long long *lc = &thr_cnt[(size_t) tid * (size_t) n_own];
                        for(size_t i = i0; i < i1; i++) {
                            const int ul = g_recv[i].u_leaf;
                            if(ul >= 0 && ul < NTopleaves) {
                                const int s = leaf_slot[ul];
                                if(s >= 0) {lc[s]++;}
                            }
                        }
#pragma omp barrier
#pragma omp single
                        {
                            for(int s = 0; s < n_own; s++) {
                                g_own[s].recv_first = acc;
                                for(int t = 0; t < team_n; t++) {
                                    thr_cur[(size_t) t * (size_t) n_own + (size_t) s] = acc;
                                    acc += thr_cnt[(size_t) t * (size_t) n_own + (size_t) s];
                                }
                                g_own[s].recv_end = acc;
                            }
                            try { sorted_recv.resize((size_t) acc); }
                            catch(const std::bad_alloc &) { resize_oom = 1; }
                        }
                        if(!resize_oom) {
                            long long *lcur = &thr_cur[(size_t) tid * (size_t) n_own];
                            for(size_t i = i0; i < i1; i++) {
                                const int ul = g_recv[i].u_leaf;
                                if(ul >= 0 && ul < NTopleaves) {
                                    const int s = leaf_slot[ul];
                                    if(s >= 0) {sorted_recv[(size_t) (lcur[s]++)] = g_recv[i];}
                                }
                            }
                        }
                    }
                    if(resize_oom) {throw std::bad_alloc();}
                } else
#endif
                {
                    for(size_t i = 0; i < n_recv; i++) {
                        const int ul = g_recv[i].u_leaf;
                        if(ul >= 0 && ul < NTopleaves) {
                            const int s = leaf_slot[ul];
                            if(s >= 0) {bcnt[s]++;}
                        }
                    }
                    std::vector<long long> bcur((size_t) n_own, 0);
                    for(int s = 0; s < n_own; s++) {
                        g_own[s].recv_first = acc;
                        bcur[s] = acc;
                        acc += bcnt[s];
                        g_own[s].recv_end = acc;
                    }
                    sorted_recv.resize((size_t) acc);
                    for(size_t i = 0; i < n_recv; i++) {
                        const int ul = g_recv[i].u_leaf;
                        if(ul >= 0 && ul < NTopleaves) {
                            const int s = leaf_slot[ul];
                            if(s >= 0) {sorted_recv[(size_t) (bcur[s]++)] = g_recv[i];}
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
    if(!g_map_this_tree && g_n_tree > 0) {
        /* This tree ran unmapped up to its first successful map build: commit its
         * unmapped rate to the baseline now (never on a moment refresh or failed build). */
        g_E_off_last = g_E_tree; g_n_off_last = g_n_tree; g_E_tree = 0; g_n_tree = 0;
        g_off_censored = g_cur_censored; g_cur_censored = 0;
        g_off_vol_censored = g_cur_vol_censored; g_cur_vol_censored = 0;
    }
    g_valid = 1;
    g_build_hmax_gen = force_hmax_refresh_generation();
    g_e_fresh = -1; g_E_decay = 0;
    const double t_build = MPI_Wtime() - t_call;
    g_b_local = g_map_this_tree ? g_b_local + t_build : t_build;   /* every map build of this tree (moment refreshes too) */
    g_b_dirty = 1;   /* synced into g_B_all on the next discovery vote, or at tree close if no discovery runs */
    g_map_this_tree = 1;
}

} /* namespace */

/* a tree build starts here, or the tree is freed: only a completed build or moment refresh re-arms the deferred build */
void source_reach_map_invalidate(void) {g_valid = 0; g_tree_ti = -1; g_t_tree0 = MPI_Wtime();}


void source_reach_map_build(int usable)
{
    g_valid = 0;
    g_now_ti = -1;
    const double t_call = MPI_Wtime();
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
                   mapped tree with measured discoveries -- and is then used as it stands. A volume-aborted cold call never
                   completed Alltoallv or the receiver walk, so its duration is not a measured off-rate: keep the map until
                   either an uncensored unmapped sample exists or two consecutive mapped trees see zero symmetric discoveries. */
                if(!(saved > g_B_all) && !skip_once && !g_off_vol_censored) {
                    g_wanted = 0; g_E_nogain = g_E_off_last;
                    if(ThisTask == 0) {printf("source-reach map: off (saved %g s, cost %g s per tree)\n", saved, g_B_all); fflush(stdout);}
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
        } else if(g_n_tree > 0) {g_unused_mapped_trees = 0; g_E_off_last = g_E_tree; g_n_off_last = g_n_tree; g_off_censored = g_cur_censored; g_off_vol_censored = g_cur_vol_censored;}
        g_cur_censored = 0;
        g_cur_vol_censored = 0;
        g_E_tree = 0; g_n_tree = 0; g_map_this_tree = 0;
        g_last_tree_gen = tree_gen;
    }
    g_tree_ti = All.Ti_Current; g_tree_usable = usable;
    /* Defer the map build until the first SYMMETRIC discovery (or end of hydro at this
     * All.Ti_Current): density() is ONEWAY and force_update_hmax() updates KernelRadius
     * and divVmax right after, so building pre-density would both waste a build and
     * leave most leaves marked stale before the very first SYMMETRIC corridor walk. */
    release_all();
}

void source_reach_map_build_if_due(void)
{
    if(!g_wanted || g_tree_ti != All.Ti_Current) {return;}   /* rank-uniform */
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
    if(All.TotNumPart <= 0 ||
       (long long) GlobNumForceUpdate * SRM_STALE_REFRESH_ACTIVE_INV_FRAC < (long long) All.TotNumPart) {
        g_tree_ti = -1;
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
        build_now(g_tree_usable);
    }
    cpu_charge_child(CPU_TREEBUILD, cpu_minus_children(timediff(t_srm, my_second()), child0_srm));
}

void source_reach_map_drop(void)
{
    /* Drop any cached map and disarm deferred builds at All.Ti_Current without altering
     * the open tree's timing/gate account (e.g. after Hermite corrector rewrites P[i].Pos). */
    release_all();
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
    if(g_valid || g_tree_ti != All.Ti_Current || g_E_nogain >= 0) {return -1.0;}
    return (g_b_local >= 0) ? g_b_local : g_tb_local;   /* what the map would cost: its last build, or the tree build it is part of */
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
             * this truncated (or zero) unmapped baseline until an uncensored off-rate exists. */
            g_off_vol_censored = 1;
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
    const struct NODE *nop = &Nodes[DomainNodeIndex[leaf]];
    const double hw = (double) g_own[slot].half_len;
    double s[3];
    gx_extended_wrapped_separation((double) nop->center[0] - pos[0], (double) nop->center[1] - pos[1], (double) nop->center[2] - pos[2], hw, &s[0], &s[1], &s[2]);
    if(!(s[0] <= hw && s[1] <= hw && s[2] <= hw)) {return -1;}
    return slot;
}

int source_reach_map_verdict(int query_leaf, int leaf, int leaf_node, double leaf_len_now, const double pos[3], double h_q,
                             unsigned int type_mask, double j_reach_scale)
{
    if(!g_valid || g_now_ti != All.Ti_Current || query_leaf < 0 || leaf < 0 || leaf >= NTopleaves) {return -1;}
    if(!(j_reach_scale <= g_scale_max) || g_stale[leaf]) {return -1;}
    const struct NODE *nop = &Nodes[leaf_node];
    const double hn = 0.5 * leaf_len_now;
    /* r < h_q: the query's own radius against the leaf's box */
    if(gx_extended_overlap_wrap_and_test((double) nop->center[0] - pos[0], (double) nop->center[1] - pos[1], (double) nop->center[2] - pos[2], hn, hn, hn, h_q)) {return 1;}
    /* r < s h_j: only while the leaf has moved and grown no more than its lists allowed for */
    const double widen = TREE_NODE_WIDENING_DELTA((double) Extnodes[leaf_node].vmax, g_now_drift);
    const double growth = (double) Extnodes[leaf_node].divVmax * g_now_drift;
    if(!(widen <= (double) g_widen_allowed[leaf]) || !(growth <= (double) g_growth_allowed[leaf])) {return -1;}
    const OwnLeaf &own = g_own[query_leaf];
    const SourceReachEntry *e = find_entry(g_recv, own.recv_first, own.recv_end, own.leaf, leaf, 1);
    if(!e) {return 0;}
    double reach = -1;
    for(int t = 0; t < 6; t++) {if((type_mask & (1u << t)) && (double) e->reach[t] > reach) {reach = (double) e->reach[t];}}
    if(reach < 0) {return 0;}
    const double grown = grown_radius(reach, growth);
    if(!(grown >= 0)) {return -1;}
    double cc[3], hw[3];
    for(int k = 0; k < 3; k++) {
        cc[k] = (double) nop->center[k] + 0.5 * ((double) e->lo[k] + (double) e->hi[k]) - pos[k];
        hw[k] = 0.5 * ((double) e->hi[k] - (double) e->lo[k]) + widen;
        hw[k] += 1.0e-12 * (fabs((double) nop->center[k]) + hw[k]);   /* the box is re-formed in double from float offsets: round outward */
    }
    return gx_extended_overlap_wrap_and_test(cc[0], cc[1], cc[2], hw[0], hw[1], hw[2], j_reach_scale * grown) ? 1 : 0;
}

int source_reach_map_mark_stale(int leaf)
{
    if(leaf < 0 || leaf >= (int) g_stale.size()) {return 0;}
    if(__atomic_exchange_n(&g_stale[leaf], (unsigned char) 1, __ATOMIC_RELAXED) == 0) {
        __atomic_fetch_add(&g_stale_count, 1, __ATOMIC_RELAXED);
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
    if(i < 0 || i >= (int) g_covered.size()) {return 0;}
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
    if(i < 0 || j < 0 || i >= (int) g_covered.size() || j >= (int) g_covered.size()) {return;}
    const float c = g_covered[i]; g_covered[i] = g_covered[j]; g_covered[j] = c;
}

void source_reach_map_clear_slot(int i)
{
    if(i >= 0 && i < (int) g_covered.size()) {g_covered[i] = -1.0f;}
}
