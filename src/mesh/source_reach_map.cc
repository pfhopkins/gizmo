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
#include "../gravity/force_node_drift_sync.h"  /* tree_node_ti_current_acquire */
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

/* Compact host-RAM snapshot of the replicated top-level tree built once per
 * source_reach_map_build() so for_remote_leaves_near() walks host memory instead
 * of device-placed Nodes[] over NVLink-C2C. Child/sibling indices are normalized
 * to [0, NTopnodes) (or -1 when leaving the top-level tree). */
struct TopTreeWalkNode {
    double center[3];
    double half_len;
    float half_enclose;
    int next_rel;
    int sib_rel;
    int leaf;
};

int g_valid = 0;
/* Demand gate.  Every decision is rank-uniform (taken from vote results); only the local timings differ per rank. */
int g_wanted = 0;                 /* the map is to be built */
integertime g_tree_ti = -1;       /* time of the last tree build or moment refresh; -1 if unavailable */
int g_tree_usable = 0;            /* that build's usable flag */
int g_tree_tried = 0;             /* 1 once a map build was attempted for the current tree or moment refresh */
double g_t_tree0 = -1, g_t_lastbuild_end = -1;   /* local wall clock: start of the current tree build, start of the last map build call */
double g_tb_local = 0, g_b_local = -1;           /* local: last tree build time; map build time summed over the last mapped tree (-1: never built) */
double g_tb_all = -1.0;           /* slowest rank's last tree build time (-1: not yet observed in a vote) */
double g_E_tree = 0;              /* corridor imbalance (slowest - fastest rank) summed over the current tree so far */
double g_Q_tree = 0;              /* largest per-rank query count summed over those discoveries */
double g_Q_first_tree = 0;        /* largest per-rank query count of the current tree's first counted discovery */
double g_Q_tree_mult = 1.0;       /* observed ratio of full-tree query volume to first-discovery volume (clamped [1, 16]) */
int g_map_this_tree = 0;          /* the current tree has a map */
double g_E_off_last = 0;          /* that sum over the last tree, or tree part, without a map */
double g_Q_off_last = 0;          /* its summed query volume */
double g_rate_off_reliable = 0.0; /* unmapped imbalance rate per query (s/query) learned from substantial unmapped work */
double g_E_failed = -1.0;         /* the unmapped imbalance watermark at which a map build last failed (-1: never failed) */
double g_E_last_attempt = 0.0;    /* unmapped imbalance (observed or predicted) that triggered the last build attempt */
double g_R_mapped_last = 0.0;     /* residual imbalance rate per query (s/query) observed on the last dropped mapped tree */
int g_dropped_once = 0;           /* nonzero once a map was dropped as unprofitable or failed to build */
double g_B_all = -1;              /* the map's build cost, slowest rank (-1: never built) */
double g_e_fresh = -1;            /* corridor imbalance of the first discovery on the current map (-1: none yet) */
double g_q_fresh = 0;             /* that discovery's largest per-rank query count */
int g_cur_censored = 0;           /* the current tree's no-map imbalance includes a stopped cold call (a lower bound) */
int g_off_censored = 0;           /* the no-map baseline in g_E_off_last is such a lower bound */
double g_E_decay = 0;             /* imbalance above that, summed since: the map's decay, to set against a rebuild */
integertime g_build_ti = 0;
double g_lifetime_drift = 0.0;    /* undilated drift factor over the tree's expected lifetime, from the build */
double g_scale_max = 1.0;         /* the largest j-side reach scale the lists cover */
std::vector<float> g_widen_allowed, g_growth_allowed;   /* per top leaf: motion and growth (divVmax x drift) the build allowed for */
std::vector<unsigned char> g_stale;                      /* per top leaf */
std::vector<float> g_top_enclose;                        /* per top-level node: half side of a cube on its centre holding every leaf below at the build */
std::vector<TopTreeWalkNode> g_top_walk;                 /* build-time host snapshot of top-level tree */
std::vector<SourceReachEntry> g_recv;                   /* lists for this rank's leaves U, sorted by (U, T) */
std::vector<float> g_covered;                            /* per particle slot: its radius at the build, rounded down; -1 = not a member then */
std::vector<OwnLeaf> g_own;                              /* sorted by leaf */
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

/* Room the lists leave for a member's radius to rise other than by drift (the density update sets a new one at the time of the
 * build): a member is listed as if its radius were this factor larger, so a rise within it keeps the map valid.  Larger lists
 * cost envelopes; a rise beyond it turns the member's leaf to the node bound until the next build.  The value is a measured
 * performance choice, not a bound: on the fire and nuclear-zoom test problems all but ~1 in 50,000 post-density radii stay
 * within 10% of their value at the build (most within 1%), and 1.25 bought fewer stale leaves at more envelopes. */
const double SOURCE_REACH_RADIUS_MARGIN = 1.1;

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
    return gx_extended_overlap_wrap_and_test(cc[0], cc[1], cc[2], hw[0], hw[1], hw[2], j_reach_scale * grown) ? 1 : 0;
}

inline int own_slot(int leaf)
{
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

/* Every other rank's top leaf whose cube meets the box (centre c, half widths hw) widened by R: f(leaf, uc, uh).
 * Walks the host-RAM snapshot of the replicated top-level tree only, never below a top leaf. */
template <class F>
void for_remote_leaves_near(const double c[3], const double hw[3], double R, F &&f)
{
    const int n_top = (int) g_top_walk.size();
    int idx = (n_top > 0) ? 0 : -1;
    while(idx >= 0 && idx < n_top) {
        const TopTreeWalkNode &tw = g_top_walk[idx];
        const double h = (double) tw.half_enclose;
        const int near = gx_extended_overlap_wrap_and_test(tw.center[0] - c[0], tw.center[1] - c[1],
                                                           tw.center[2] - c[2], h + hw[0], h + hw[1], h + hw[2], R);
        if(tw.leaf >= 0) {
            if(near && DomainTask[tw.leaf] != ThisTask) {f(tw.leaf, tw.center, (double) tw.half_len);}
            idx = tw.sib_rel;
        } else {
            idx = near ? tw.next_rel : tw.sib_rel;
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
int build_own_lists(std::vector<std::vector<SourceReachEntry>> &per_thread, const ModeBHostTreeView *hv)
{
    const int tree_slots = All.TreeParticleSlots, local_end = All.TreeNodeIndexBase + MaxNodes;
    const int use_hv = (hv && hv->nodes && hv->nextnode && hv->father &&
                        hv->tree_base == All.TreeNodeIndexBase && hv->tree_slots >= tree_slots) ? 1 : 0;
    const int hv_base = use_hv ? hv->tree_base : 0;
    const int hv_nnodes = use_hv ? hv->num_nodes : 0;
    const ModeBHostNode *hv_nodes = use_hv ? hv->nodes : nullptr;
    const int *hv_nextnode = use_hv ? hv->nextnode : nullptr;
    const int *hv_father = use_hv ? hv->father : nullptr;
    const int n_own = (int) g_own.size();
    /* Strict per-batch member budget (~1M members ~ 72 MB peak temp storage across all threads):
     *   0. Count exact per-leaf members in parallel (read-only walk, zero allocation) so batches
     *      stay strictly bounded even under extreme inhomogeneous collapse.
     *   1. Normal leaves (nm <= kMaxBatchMembers) are packed into exact batches with total members
     *      <= kMaxBatchMembers: Phase 1 builds 8 sorted octants per leaf and collects (t, u) pairs,
     *      Phase 2 evaluates all (t, u) pairs in parallel with O(1) per-octant culling.
     *   2. Any single oversized leaf (nm > kMaxBatchMembers) is streamed in <= kMaxBatchMembers
     *      member chunks, evaluated in parallel per chunk, and merged in double precision per u_leaf
     *      before emitting identical SourceReachEntry bounds. */
    const size_t kMaxBatchMembers = 1u << 20;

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
        const int t_off = t_node - hv_base;
        const int t_in_hv = (use_hv && t_off >= 0 && t_off < hv_nnodes);
        const int stop = t_in_hv ? hv_nodes[t_off].sibling : Nodes[t_node].u.d.sibling;
        int p = t_in_hv ? hv_nodes[t_off].nextnode : Nodes[t_node].u.d.nextnode;
        size_t cnt = 0;
        while(p >= 0 && p != stop) {
            if(p < tree_slots) {
                const int father_p = use_hv ? hv_father[p] : Father[p];
                if(father_p >= 0 && P[p].Mass > 0) {cnt++;}
                p = use_hv ? hv_nextnode[p] : Nextnode[p];
            } else if(p >= All.TreeNodeIndexBase && p < local_end) {
                const int p_off = p - hv_base;
                p = (use_hv && p_off >= 0 && p_off < hv_nnodes) ? hv_nodes[p_off].nextnode : Nodes[p].u.d.nextnode;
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
            const int t_off = t_node - hv_base;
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
                            const int father_p = use_hv ? hv_father[p] : Father[p];
                            if(father_p >= 0 && P[p].Mass > 0) {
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
                            p = use_hv ? hv_nextnode[p] : Nextnode[p];
                        } else if(p >= All.TreeNodeIndexBase && p < local_end) {
                            const int p_off = p - hv_base;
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
                    for_remote_leaves_near(tc, thw, chunk_reach_max, [&](int u, const double uc[3], double uh) {
                        SourceReachWorkItem wi;
                        wi.batch_leaf = 0;
                        wi.u_leaf     = u;
                        wi.uc[0] = uc[0]; wi.uc[1] = uc[1]; wi.uc[2] = uc[2];
                        wi.uh = uh;
                        chunk_work.push_back(wi);
                    });
                } catch(...) {
                    failed = 1;
                    break;
                }
                const long long n_work = (long long) chunk_work.size();
                if(n_work == 0) {continue;}

                std::vector<std::vector<SourceReachDoubleAccum>> chunk_thr;
                try {
                    chunk_thr.resize(per_thread.size());
                } catch(...) {
                    failed = 1;
                    break;
                }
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
                if(failed) {break;}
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
                    break;
                }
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
        std::vector<std::vector<SourceReachWorkItem>> leaf_work;
        try {
            batch_leaves.resize((size_t) nb);
            leaf_work.resize((size_t) nb);
        } catch(...) {
            failed = 1;
            break;
        }

        /* Phase 1: gather members into 8 octants per leaf and collect candidate remote leaves. */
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
                const int t_off = t_node - hv_base;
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
                    if(p < tree_slots) {
                        const int father_p = use_hv ? hv_father[p] : Father[p];
                        if(father_p >= 0 && P[p].Mass > 0) {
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
                        p = use_hv ? hv_nextnode[p] : Nextnode[p];
                    } else if(p >= All.TreeNodeIndexBase && p < local_end) {
                        const int p_off = p - hv_base;
                        p = (use_hv && p_off >= 0 && p_off < hv_nnodes) ? hv_nodes[p_off].nextnode : Nodes[p].u.d.nextnode;
                    } else {
                        break;   /* an own leaf holds only local nodes and particles */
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
                std::vector<SourceReachWorkItem> &lw = leaf_work[b];
                for_remote_leaves_near(tc, thw, t_reach_max, [&](int u, const double uc[3], double uh) {
                    SourceReachWorkItem wi;
                    wi.batch_leaf = b;
                    wi.u_leaf     = u;
                    wi.uc[0] = uc[0]; wi.uc[1] = uc[1]; wi.uc[2] = uc[2];
                    wi.uh = uh;
                    lw.push_back(wi);
                });
            } catch(...) {failed = 1;}
        }

        if(failed || behind) {break;}

        /* Flatten candidate (leaf, remote_leaf) pairs for balanced Phase-2 work distribution. */
        std::vector<SourceReachWorkItem> batch_work;
        try {
            size_t total_work = 0;
            for(int b = 0; b < nb; b++) {total_work += leaf_work[b].size();}
            batch_work.reserve(total_work);
            for(int b = 0; b < nb; b++) {
                batch_work.insert(batch_work.end(), leaf_work[b].begin(), leaf_work[b].end());
                std::vector<SourceReachWorkItem>().swap(leaf_work[b]);
            }
        } catch(...) {
            failed = 1;
            break;
        }
        std::vector<std::vector<SourceReachWorkItem>>().swap(leaf_work);

        /* Phase 2: evaluate all (t, u) pairs across threads with O(1) 8-octant culling. */
        const long long n_work = (long long) batch_work.size();
        if(n_work == 0) {continue;}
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
    }
    return failed ? 1 : (behind ? 2 : 0);
}

inline bool by_u_then_t(const SourceReachEntry &a, const SourceReachEntry &b) {return a.u_leaf < b.u_leaf || (a.u_leaf == b.u_leaf && a.t_leaf < b.t_leaf);}

void release_all(void)
{
    g_valid = 0;
    std::vector<SourceReachEntry>().swap(g_recv);
    std::vector<OwnLeaf>().swap(g_own);
    std::vector<float>().swap(g_covered);
    std::vector<float>().swap(g_widen_allowed);
    std::vector<float>().swap(g_growth_allowed);
    std::vector<unsigned char>().swap(g_stale);
    std::vector<float>().swap(g_top_enclose);
    std::vector<TopTreeWalkNode>().swap(g_top_walk);
    g_map = nullptr;
}

/* Before the map has ever been built, estimate its build cost as a fraction of the full
 * treebuild + LET exchange time (g_tb_local / g_tb_all). Using 1.0 * tb dramatically overestimates
 * map build cost (e.g. ~1.16 s vs actual ~0.07 s on nuclear zooms), stalling activation for dozens
 * of steps; once built once, g_b_local / g_B_all hold the exact measured cost and g_R_mapped_last
 * gates reactivation on estimated savings exceeding g_B_all. */
static constexpr double SOURCE_REACH_COLD_COST_TB_FRAC = 0.25;
/* Minimum query volume for an unmapped tree/call to calibrate g_rate_off_reliable without
 * fixed-jitter pollution on tiny-query steps. */
static constexpr double SOURCE_REACH_RATE_MIN_Q_FLOOR = 10000.0;
static constexpr double SOURCE_REACH_RATE_MIN_Q = 100000.0;

inline void update_rate_off_reliable(double e_unmapped, double q_unmapped, int censored)
{
    if(!(q_unmapped >= SOURCE_REACH_RATE_MIN_Q_FLOOR) || !(e_unmapped > 0.0)) {return;}
    const double cost_ref = (g_B_all >= 0.0) ? g_B_all
                          : ((g_tb_all >= 0.0) ? (SOURCE_REACH_COLD_COST_TB_FRAC * g_tb_all) : 0.0);
    if(!censored) {
        const int allow = (g_rate_off_reliable <= 0.0)
            ? ((cost_ref > 0.0 && e_unmapped > 0.5 * cost_ref) || q_unmapped >= SOURCE_REACH_RATE_MIN_Q)
            : (q_unmapped >= SOURCE_REACH_RATE_MIN_Q);
        if(allow) {
            const double r_new = e_unmapped / q_unmapped;
            if(g_rate_off_reliable <= 0.0) {
                g_rate_off_reliable = r_new;
            } else {
                /* Damped update with 2x upward clamp so a single transient fabric spike cannot
                 * poison g_rate_off_reliable and lock the map ON permanently across small trees. */
                g_rate_off_reliable = 0.5 * g_rate_off_reliable + 0.5 * DMIN(r_new, 2.0 * g_rate_off_reliable);
            }
        }
    } else if(g_rate_off_reliable <= 0.0 && q_unmapped >= SOURCE_REACH_RATE_MIN_Q) {
        /* Conservative lower bound from a stopped cold walk on a large call so subsequent
         * large trees can predictively build without waiting for another unmapped stall. */
        g_rate_off_reliable = e_unmapped / q_unmapped;
    }
}

/* A build that did not complete, from the vote all ranks agree on: 1 = not possible on this tree (a partial tree, members
 * behind the current time), retried at the next tree; 0 = it failed doing the work (allocation, a reach that cannot be
 * bounded, an exchange too large, or a configuration where it can never work): its time is charged as the map's cost and
 * the map is off until the corridor imbalance again exceeds both that cost and the imbalance it was wanted at. */
void build_failed(int vote, double t_call)
{
    g_tree_ti = -1;   /* not repeated before the next tree */
    g_tree_tried = 1;
    if(vote == 0 && g_wanted) {
        const double t_failed = MPI_Wtime() - t_call;
        g_b_local = g_map_this_tree ? g_b_local + t_failed : t_failed;   /* every attempt of this tree, as for a successful build */
        g_wanted = 0; g_dropped_once = 1;
        g_E_failed = DMAX(g_E_failed, DMAX(g_E_off_last, g_E_last_attempt));
        if(ThisTask == 0) {printf("source-reach map: off (its build failed)\n"); fflush(stdout);}
    }
    release_all();
}

/* A time in microseconds for the gate's 64-bit vote. */
inline long long vote_us(double t) {return (t > 0) ? (long long) (t * 1.0e6) : 0;}

/* Collective actual build of the source-reach map for the current tree (called lazily from
 * source_reach_map_build_if_due once a symmetric discovery justifies the build cost). */
void source_reach_map_build_now(int usable)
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

    g_map = &mode_b_topleaf_map_current();
    g_build_ti = All.Ti_Current;
    tree_lifetime_ensure();   /* collective, rank-uniform here: computed by the LET build, or now */
    g_lifetime_drift = tree_lifetime_drift();
    g_scale_max = gizmo_ghost_safety_factor() * gizmo_ghost_safety_factor();
    std::vector<int> send_counts(NTask, 0), recv_counts(NTask, 0), send_offsets(NTask, 0), recv_offsets(NTask, 0);
    std::vector<SourceReachEntry> outgoing;
    try {
        g_widen_allowed.assign(NTopleaves, 0.0f);
        g_growth_allowed.assign(NTopleaves, 0.0f);
        g_stale.assign(NTopleaves, 0);
        g_covered.assign(All.TreeParticleSlots > 0 ? All.TreeParticleSlots : 0, -1.0f);
        g_own.clear();
        const int base = All.TreeNodeIndexBase;
        const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready();
        const int use_hv_nodes = (hv && hv->nodes && hv->tree_base == base) ? 1 : 0;
        const int hv_nnodes = use_hv_nodes ? hv->num_nodes : 0;
        const ModeBHostNode *hv_nodes = use_hv_nodes ? hv->nodes : nullptr;
        for(int t = 0; t < NTopleaves; t++) {
            const int no = DomainNodeIndex[t];
            const int off = no - base;
            const int in_hv = (use_hv_nodes && off >= 0 && off < hv_nnodes);
            /* every rank holds the owner's speed and growth bounds here, bit-identical, just exchanged with the top-leaf moments,
               so every rank rounds them to the same allowance the owner's lists were tested with (or less) */
            const double vmax = in_hv ? hv_nodes[off].vmax : (double) Extnodes[no].vmax;
            const double divVmax = in_hv ? hv_nodes[off].divVmax : (double) Extnodes[no].divVmax;
            const double nlen = in_hv ? hv_nodes[off].len : (double) Nodes[no].len;
            g_widen_allowed[t] = float_at_or_below(TREE_NODE_WIDENING_DELTA(vmax, g_lifetime_drift));
            g_growth_allowed[t] = float_at_or_below(divVmax * g_lifetime_drift);
            if(DomainTask[t] == ThisTask) {
                OwnLeaf own; own.leaf = t; own.half_len = float_at_or_below(0.5 * nlen);
                own.recv_first = own.recv_end = 0;
                g_own.push_back(own);
            }
        }
        /* pruning sizes of the replicated top-level tree, from the leaves up (children sit above their father in Nodes) */
        const int use_hv_top = (use_hv_nodes && NTopnodes <= hv_nnodes);
        g_top_enclose.assign(NTopnodes, 0.0f);
        for(int k = 0; k < NTopnodes; k++) {
            const double nlen = use_hv_top ? hv_nodes[k].len : (double) Nodes[base + k].len;
            g_top_enclose[k] = float_at_or_above(0.5 * nlen);
        }
        for(int k = NTopnodes - 1; k >= 1; k--) {
            const int f = (use_hv_top ? hv_nodes[k].father : Nodes[base + k].u.d.father) - base;
            if(f < 0 || f >= NTopnodes) {continue;}
            double d = 0;
            for(int c = 0; c < 3; c++) {
                const double ck = use_hv_top ? hv_nodes[k].center[c] : (double) Nodes[base + k].center[c];
                const double cf = use_hv_top ? hv_nodes[f].center[c] : (double) Nodes[base + f].center[c];
                d = DMAX(d, fabs(ck - cf));
            }
            const double need = d + (double) g_top_enclose[k];
            if(need > (double) g_top_enclose[f]) {g_top_enclose[f] = float_at_or_above(need);}
        }
        g_top_walk.resize((size_t) NTopnodes);
        for(int k = 0; k < NTopnodes; k++) {
            TopTreeWalkNode &tw = g_top_walk[(size_t) k];
            int nxt, sib;
            if(use_hv_top) {
                const ModeBHostNode &hn = hv_nodes[k];
                tw.center[0] = hn.center[0];
                tw.center[1] = hn.center[1];
                tw.center[2] = hn.center[2];
                tw.half_len = 0.5 * hn.len;
                nxt = hn.nextnode;
                sib = hn.sibling;
            } else {
                const struct NODE &nd = Nodes[base + k];
                tw.center[0] = (double) nd.center[0];
                tw.center[1] = (double) nd.center[1];
                tw.center[2] = (double) nd.center[2];
                tw.half_len = 0.5 * (double) nd.len;
                nxt = nd.u.d.nextnode;
                sib = nd.u.d.sibling;
            }
            tw.half_enclose = g_top_enclose[(size_t) k];
            tw.next_rel = (nxt >= base && nxt < base + NTopnodes) ? (nxt - base) : -1;
            tw.sib_rel  = (sib >= base && sib < base + NTopnodes) ? (sib - base) : -1;
            tw.leaf = g_map->topleaf_of(base + k, base);
        }
#ifdef _OPENMP
        std::vector<std::vector<SourceReachEntry>> per_thread(omp_get_max_threads());
#else
        std::vector<std::vector<SourceReachEntry>> per_thread(1);
#endif
        const int lists = build_own_lists(per_thread, hv);
        std::vector<TopTreeWalkNode>().swap(g_top_walk);
        if(lists == 1) {ok = 0;} else if(lists == 2 && ok > 1) {ok = 1;}
        size_t total = 0;
        for(auto &v : per_thread) {total += v.size();}
        std::vector<SourceReachEntry> sent; sent.reserve(total);
        for(auto &v : per_thread) {sent.insert(sent.end(), v.begin(), v.end()); std::vector<SourceReachEntry>().swap(v);}
        /* to each owner of a U, its entries, grouped by destination */
        std::vector<long long> per_dest(NTask, 0);
        for(const auto &e : sent) {per_dest[DomainTask[e.u_leaf]]++;}
        long long off = 0;
        for(int r = 0; r < NTask; r++) {
            if(per_dest[r] * (long long) sizeof(SourceReachEntry) > (long long) INT_MAX || off * (long long) sizeof(SourceReachEntry) > (long long) INT_MAX) {ok = 0;}
            send_counts[r] = (int) (per_dest[r] * (long long) sizeof(SourceReachEntry));
            send_offsets[r] = (int) (off * (long long) sizeof(SourceReachEntry));
            off += per_dest[r];
        }
        outgoing.resize(sent.size());
        std::vector<long long> cursor(NTask, 0);
        for(int r = 1; r < NTask; r++) {cursor[r] = cursor[r - 1] + per_dest[r - 1];}
        for(const auto &e : sent) {outgoing[cursor[DomainTask[e.u_leaf]]++] = e;}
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
    try {if(ok) {g_recv.resize((size_t) (recv_bytes / (long long) sizeof(SourceReachEntry)));}} catch(const std::bad_alloc &) {ok = 0;}
    MPI_Allreduce(&ok, &ok_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(ok_all < 2) {build_failed(ok_all, t_call); return;}
    MPI_Alltoallv(outgoing.data(), send_counts.data(), send_offsets.data(), MPI_BYTE,
                  g_recv.data(), recv_counts.data(), recv_offsets.data(), MPI_BYTE, MPI_COMM_WORLD);
    std::vector<SourceReachEntry>().swap(outgoing);
    {
        std::sort(g_recv.begin(), g_recv.end(), by_u_then_t);
        long long a = 0;
        for(auto &own : g_own) {
            while(a < (long long) g_recv.size() && g_recv[a].u_leaf < own.leaf) {a++;}
            own.recv_first = a;
            while(a < (long long) g_recv.size() && g_recv[a].u_leaf == own.leaf) {a++;}
            own.recv_end = a;
        }
    }
    g_valid = 1;
    g_build_gen++;
    g_split_prep_cache.valid = 0;
    g_E_failed = -1.0;
    g_e_fresh = -1; g_E_decay = 0;
    const double t_work = MPI_Wtime() - t_call;
    double t_build_max = t_work;
    if(NTask > 1) {MPI_Allreduce(&t_work, &t_build_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);}
    const double t_build_local = MPI_Wtime() - t_call;
    g_b_local = g_map_this_tree ? g_b_local + t_build_local : t_build_local;   /* every map build of this tree (incl. collective) */
    g_B_all = (g_map_this_tree && g_B_all >= 0.0) ? (g_B_all + DMAX(t_build_max, 0.0)) : DMAX(t_build_max, 0.0);
    g_map_this_tree = 1;
}

} /* namespace */

/* a tree build starts here, or the tree is freed: only a completed build or moment refresh re-arms the build at a discovery */
void source_reach_map_invalidate(void) {g_valid = 0; g_build_gen++; g_split_prep_cache.valid = 0; g_tree_ti = -1; g_tree_tried = 0; g_t_tree0 = MPI_Wtime();}


void source_reach_map_build(int usable)
{
    g_valid = 0;
    g_now_ti = -1;
    const double t_call = MPI_Wtime();
    if(g_t_tree0 > g_t_lastbuild_end) {   /* a new tree (not a moment refresh): close the last tree's account */
        g_tb_local = t_call - g_t_tree0;
        if(g_map_this_tree) {
            /* saved = the imbalance the same query volume had without the map, at the unmapped rate per query,
             * minus what it had with it. Normalizing by query volume (not raw discovery count) prevents a single
             * large-step outlier from hallucinating savings across many small-query discoveries on later trees.
             * When turning the map off, retain its observed residual mapped rate (g_R_mapped_last = g_E_tree / g_Q_tree)
             * ONLY if expected_off > g_B_all: a tiny-query mapped tail with expected_off <= g_B_all could not have
             * repaid the build even with zero residual imbalance, and its tiny g_Q_tree turns fixed jitter into an
             * inflated s/query rate that would lock the map off on subsequent large-query trees. When
             * expected_off > g_B_all and saved still <= g_B_all, the map genuinely failed to reduce imbalance at
             * scale, so recording g_R_mapped_last stops ON/OFF oscillation while still allowing reactivation if a
             * larger or more imbalanced tree produces (g_E_tree - g_R_mapped_last * g_Q_tree) > cost. */
            const double rate_off = (g_rate_off_reliable > 0.0)
                ? g_rate_off_reliable
                : ((g_Q_off_last > 0.0) ? (g_E_off_last / g_Q_off_last) : 0.0);
            const double expected_off = (g_Q_tree > 0.0) ? (rate_off * g_Q_tree) : 0.0;
            const double saved = expected_off - g_E_tree;
            /* the map did not save more than it cost: drop it.  A no-map rate that is only a lower bound (a stopped cold call)
               skips this decision once -- the first mapped tree, which carries the build at the first timestep assignment -- and
               is then used as it stands; a wrong drop is corrected by the next unmapped tree, which measures the true rate */
            const int skip_once = g_off_censored; g_off_censored = 0;
            if(!(saved > g_B_all) && !skip_once) {
                g_wanted = 0; g_dropped_once = 1;
                if(expected_off > g_B_all && g_Q_tree > 0.0) {
                    g_R_mapped_last = g_E_tree / g_Q_tree;
                }
                if(ThisTask == 0) {printf("source-reach map: off (saved %g s, cost %g s per tree)\n", saved, g_B_all); fflush(stdout);}
            }
        } else {
            g_E_off_last = g_E_tree; g_Q_off_last = g_Q_tree; g_off_censored = g_cur_censored;
            update_rate_off_reliable(g_E_tree, g_Q_tree, g_cur_censored);
        }
        if(g_Q_first_tree > 0.0 && g_Q_tree >= g_Q_first_tree) {
            g_Q_tree_mult = DMIN(DMAX(g_Q_tree / g_Q_first_tree, 1.0), 16.0);
        }
        g_cur_censored = 0;
        g_E_tree = 0; g_Q_tree = 0; g_Q_first_tree = 0; g_map_this_tree = 0;
    }
    g_t_lastbuild_end = t_call;   /* this tree's account is open: a later call before the next tree build is a moment refresh */
    g_tree_ti = All.Ti_Current; g_tree_usable = usable; g_tree_tried = 0;
    /* Defer actual map construction to source_reach_map_build_if_due(qmax_now) so small-query
     * trees never pay an eager build cost before a qualifying symmetric discovery arrives. */
    release_all();
}

void source_reach_map_build_if_due(long long qmax_now)
{
    if(g_valid || g_tree_tried || g_tree_ti != All.Ti_Current || !g_tree_usable) {return;}   /* rank-uniform */
    int should_build = 0;
    double attempt_E = g_E_tree;
    const double est_cost = (g_B_all >= 0.0) ? g_B_all
                          : ((g_tb_all >= 0.0) ? (SOURCE_REACH_COLD_COST_TB_FRAC * g_tb_all) : -1.0);
    if(qmax_now >= 0 && est_cost >= 0.0 && g_rate_off_reliable > 0.0) {
        /* Predictive query-volume gate: when g_wanted is already set, scale qmax_now by the
         * previous tree's observed total/first query ratio so multi-discovery medium trees
         * still build while tiny-query steps stay skipped; when g_wanted is off, require this
         * discovery alone to repay est_cost. Skip without setting g_tree_tried so a larger call
         * later on the same step can still build. */
        const double q_eff = g_wanted ? ((double) qmax_now * g_Q_tree_mult) : (double) qmax_now;
        const double pred_off = g_rate_off_reliable * q_eff;
        const double pred_saved = (g_rate_off_reliable - g_R_mapped_last) * q_eff;
        if(pred_saved > est_cost && pred_off > g_E_failed) {
            should_build = 1;
            attempt_E = DMAX(g_E_tree, pred_off);
            if(!g_wanted) {
                g_wanted = 1;
                if(ThisTask == 0) {
                    printf("source-reach map: on (predictive Qmax=%lld, est saved %g s > cost %g s)\n",
                           qmax_now, pred_saved, est_cost);
                    fflush(stdout);
                }
            }
        }
    } else if(g_wanted) {
        should_build = 1;
        attempt_E = DMAX(g_E_tree, g_E_off_last);
    }
    if(!should_build) {return;}
    g_E_last_attempt = attempt_E;
    if(!g_map_this_tree) {
        if(g_Q_tree > 0.0) {
            g_E_off_last = g_E_tree; g_Q_off_last = g_Q_tree; g_off_censored = g_cur_censored;
            update_rate_off_reliable(g_E_tree, g_Q_tree, g_cur_censored);
        }
        g_E_tree = 0; g_Q_tree = 0; g_Q_first_tree = 0; g_cur_censored = 0;
    }
    g_tree_tried = 1;   /* tried once for this tree/refresh: a failed build is not repeated before the next one */
    source_reach_map_build_now(g_tree_usable);
}

double source_reach_map_cold_budget(void)
{
    if(g_valid || g_tree_tried || g_tree_ti != All.Ti_Current || !g_tree_usable || g_dropped_once) {return -1.0;}
    return (g_b_local >= 0) ? g_b_local : (SOURCE_REACH_COLD_COST_TB_FRAC * g_tb_local);
}

void source_reach_map_gate_fill(long long *v, double t_discovery, int stopped, long long n_queries)
{
    v[0] = -vote_us(t_discovery);                            /* -> slowest rank */
    v[1] = vote_us(t_discovery);                             /* -> fastest rank */
    v[2] = -vote_us(g_tb_local);                             /* -> slowest tree build */
    v[3] = (g_b_local < 0) ? 1 : -vote_us(g_b_local);        /* -> slowest map build; 1 = never built */
    v[4] = stopped ? -1 : 0;                                 /* -> some rank stopped its cold receiver walk */
    v[5] = -(n_queries > 0 ? n_queries : 0);                 /* -> the largest per-rank query count */
}

void source_reach_map_gate_apply(const long long *a, int symmetric)
{
    if(!symmetric) {return;}
    const double tmax = -a[0] * 1.0e-6, tmin = a[1] * 1.0e-6, tb = -a[2] * 1.0e-6;
    g_tb_all = tb;
    g_B_all = (a[3] > 0) ? -1.0 : -a[3] * 1.0e-6;
    const double e = DMAX(tmax - tmin, 0.0);
    const double q = DMAX((double) (-a[5]), 0.0);
    /* Keep mapped-tree accounting pure: if a mid-tree moment refresh dropped the map and a small
     * discovery chose to run unmapped, do not charge its unmapped imbalance to the mapped account. */
    if(!g_map_this_tree || g_valid) {
        g_E_tree += e;
        g_Q_tree += q;
        if(g_Q_first_tree <= 0.0 && q > 0.0) {g_Q_first_tree = q;}
    }
    if(g_map_this_tree && g_valid) {
        /* a map decays on a long-lived tree (members past what it allowed for fall back to the node bound); once the imbalance it has
           let back exceeds what a tree build and a map build cost, the tree is rebuilt, and the map with it (rank-uniform) */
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
    if(a[SOURCE_REACH_GATE_STOPPED] < 0) {g_cur_censored = 1;}
    if(!g_map_this_tree && !g_cur_censored && g_rate_off_reliable <= 0.0 && g_Q_tree > 0.0) {
        update_rate_off_reliable(g_E_tree, g_Q_tree, 0);
    }
    if(a[SOURCE_REACH_GATE_STOPPED] < 0 && !g_wanted && !g_map_this_tree) {
        g_wanted = 1;
        if(ThisTask == 0) {printf("source-reach map: on (cold receiver walk stopped after the map's cost)\n"); fflush(stdout);}
    }
    if(g_wanted || g_map_this_tree) {return;}
    /* the map's measured cost per tree, or before it was ever built a fraction of the tree build it is part of */
    const double cost = (g_B_all >= 0) ? g_B_all : (SOURCE_REACH_COLD_COST_TB_FRAC * tb);
    const double est_saved = g_E_tree - g_R_mapped_last * g_Q_tree;
    if(g_E_tree > cost && g_E_tree > g_E_failed && est_saved > cost) {
        g_wanted = 1;
        if(ThisTask == 0) {printf("source-reach map: on (corridor imbalance %g s, est saved %g s this tree > cost %g s)\n", g_E_tree, est_saved, cost); fflush(stdout);}
    }
}

void source_reach_map_prepare(void)
{
    if(!g_valid || g_now_ti == All.Ti_Current) {return;}
    g_now_drift = (All.Ti_Current > g_build_ti) ? get_drift_factor_undilated(g_build_ti, All.Ti_Current) : 0.0;
    g_now_ti = All.Ti_Current;
}

int source_reach_map_query_leaf_with_dist(const double pos[3], double *max_s_out)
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
    double cx, cy, cz;
    if(hv && leaf_node >= hv->tree_base && leaf_node - hv->tree_base < hv->num_nodes) {
        const ModeBHostNode &hn = hv->nodes[leaf_node - hv->tree_base];
        cx = hn.center[0]; cy = hn.center[1]; cz = hn.center[2];
    } else {
        const struct NODE *nop = &Nodes[leaf_node];
        cx = (double) nop->center[0]; cy = (double) nop->center[1]; cz = (double) nop->center[2];
    }
    const double hw = (double) g_own[slot].half_len;
    double s[3];
    gx_extended_wrapped_separation(cx - pos[0], cy - pos[1], cz - pos[2], hw, &s[0], &s[1], &s[2]);
    if(!(s[0] <= hw && s[1] <= hw && s[2] <= hw)) {return -1;}
    if(max_s_out) {
        double ms = s[0];
        if(s[1] > ms) {ms = s[1];}
        if(s[2] > ms) {ms = s[2];}
        *max_s_out = ms;
    }
    return slot;
}

int source_reach_map_query_leaf(const double pos[3])
{
    return source_reach_map_query_leaf_with_dist(pos, nullptr);
}

int source_reach_map_verdict(int query_leaf, int leaf, int leaf_node, const double pos[3], double h_q,
                             unsigned int type_mask, double j_reach_scale)
{
    if(!g_valid || g_now_ti != All.Ti_Current || query_leaf < 0 || leaf < 0 || leaf >= NTopleaves) {return -1;}
    if(!(j_reach_scale <= g_scale_max) || g_stale[leaf]) {return -1;}
    /* Read-only box length at All.Ti_Current (mode_b_walk_impl predicts without drifting Nodes[]).
     * Prefer the compact host-DRAM tree view when ready to avoid NVLink-C2C fetches. */
    const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready();
    double center[3], leaf_len, leaf_vmax, leaf_divvmax;
    integertime leaf_ti;
    if(hv && leaf_node >= hv->tree_base && leaf_node - hv->tree_base < hv->num_nodes) {
        const ModeBHostNode &hn = hv->nodes[leaf_node - hv->tree_base];
        center[0] = hn.center[0]; center[1] = hn.center[1]; center[2] = hn.center[2];
        leaf_len = hn.len;
        leaf_vmax = hn.vmax;
        leaf_divvmax = hn.divVmax;
        leaf_ti = (integertime) hn.ti_current;
    } else {
        const struct NODE *nop = &Nodes[leaf_node];
        center[0] = (double) nop->center[0]; center[1] = (double) nop->center[1]; center[2] = (double) nop->center[2];
        leaf_len = (double) nop->len;
        leaf_vmax = (double) Extnodes[leaf_node].vmax;
        leaf_divvmax = (double) Extnodes[leaf_node].divVmax;
        leaf_ti = tree_node_ti_current_acquire(leaf_node);
    }
    if(leaf_ti != All.Ti_Current) {
        const double dt_w = get_drift_factor_undilated(leaf_ti, All.Ti_Current);
        leaf_len = (double)(MyFloat)(leaf_len + TREE_NODE_WIDENING_DELTA(leaf_vmax, dt_w));
    }
    const double hn_half = 0.5 * leaf_len;
    /* r < h_q: the query's own radius against the leaf's box */
    if(gx_extended_overlap_wrap_and_test(center[0] - pos[0], center[1] - pos[1], center[2] - pos[2], hn_half, hn_half, hn_half, h_q)) {return 1;}
    /* r < s h_j: only while the leaf has moved and grown no more than its lists allowed for */
    const double widen = TREE_NODE_WIDENING_DELTA(leaf_vmax, g_now_drift);
    const double growth = leaf_divvmax * g_now_drift;
    if(!(widen <= (double) g_widen_allowed[leaf]) || !(growth <= (double) g_growth_allowed[leaf])) {return -1;}
    const OwnLeaf &own = g_own[query_leaf];
    const SourceReachEntry *e = find_entry(g_recv, own.recv_first, own.recv_end, own.leaf, leaf, 1);
    if(!e) {return 0;}
    return source_reach_entry_overlaps(*e, center, widen, growth, pos, type_mask, j_reach_scale);
}

void source_reach_map_build_split_prep(SourceReachSplitPrep &prep, unsigned int type_mask, double j_reach_scale)
{
    prep.valid = 0;
    prep.fallback_leaves.clear();
    prep.own_d_center_to_remote_inf.clear();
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
    const integertime ti_now = All.Ti_Current;
    const int ntopleaves = NTopleaves;
    long long fb_count = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(+:fb_count) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)ntopleaves))
#endif
    {
        integertime last_ti = ti_now;
        double last_dt_w = 0.0;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for(int leaf = 0; leaf < ntopleaves; leaf++) {
            SourceReachRemoteLeafPrep &rp = prep.remote[(size_t) leaf];
            if(DomainTask[leaf] == ThisTask) {
                rp.node_h = 0.0;
                rp.fallback = 0;
                continue;
            }
            const int leaf_node = DomainNodeIndex[leaf];
            double leaf_len = 0.0, leaf_vmax = 0.0, leaf_divvmax = 0.0;
            mode_b_predict_topleaf_bounds(leaf_node, hv, ti_now, type_mask, j_reach_scale,
                                          &last_ti, &last_dt_w,
                                          rp.center, &leaf_len, &rp.node_h, &leaf_vmax, &leaf_divvmax);
            rp.half_len = 0.5 * leaf_len;
            rp.widen = TREE_NODE_WIDENING_DELTA(leaf_vmax, g_now_drift);
            rp.growth = leaf_divvmax * g_now_drift;
            const unsigned char fb = (g_stale[leaf] || !(rp.widen <= (double) g_widen_allowed[leaf]) ||
                                      !(rp.growth <= (double) g_growth_allowed[leaf])) ? (unsigned char) 1 : (unsigned char) 0;
            rp.fallback = fb;
            if(fb) {fb_count++;}
        }
    }
    if(fb_count >= SOURCE_REACH_SPLIT_MAX_LINEAR_WORK) {
        prep.remote.clear();
        prep.fallback_leaves.clear();
        return;
    }
    if(fb_count > 0) {
        try {
            prep.fallback_leaves.reserve((size_t) fb_count);
            for(int leaf = 0; leaf < ntopleaves; leaf++) {
                if(prep.remote[(size_t) leaf].fallback) {prep.fallback_leaves.push_back(leaf);}
            }
        } catch(const std::bad_alloc &) {
            prep.remote.clear();
            prep.fallback_leaves.clear();
            return;
        }
    }

    /* Compute exact per-owned-leaf conservative L_inf distance from each owned leaf's center
     * to the nearest remote top leaf's live widened box using the replicated top-level tree
     * snapshot g_top_walk. Disabled under BOX_SHEARING > 1 where periodic x-wrap shifts y. */
#if !(defined(BOX_SHEARING) && (BOX_SHEARING > 1))
    const int n_top = (int) g_top_walk.size();
    const int n_own = (int) g_own.size();
    if(n_top > 0 && n_own > 0) {
        try {
            prep.own_d_center_to_remote_inf.assign((size_t) n_own, 0.0);
        } catch(const std::bad_alloc &) {
            prep.own_d_center_to_remote_inf.clear();
        }
        if((int) prep.own_d_center_to_remote_inf.size() == n_own) {
            double max_extra_half = 0.0;
            for(int idx = 0; idx < n_top; idx++) {
                const TopTreeWalkNode &tw = g_top_walk[(size_t) idx];
                if(tw.leaf < 0 || DomainTask[tw.leaf] == ThisTask) {continue;}
                const SourceReachRemoteLeafPrep &rp = prep.remote[(size_t) tw.leaf];
                double shift = 0.0;
                for(int k = 0; k < 3; k++) {
                    const double dc = fabs(rp.center[k] - tw.center[k]);
                    if(dc > shift) {shift = dc;}
                }
                const double ex = (rp.half_len - (double) tw.half_len) + shift;
                if(ex > max_extra_half) {max_extra_half = ex;}
            }
            const double eps_base = 1.0e-9 * DMAX((double) All.BoxSize, 1.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 32) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n_own * 16LL))
#endif
            for(int slot = 0; slot < n_own; slot++) {
                const int leaf_node = DomainNodeIndex[g_own[(size_t) slot].leaf];
                double c_U[3];
                if(hv && leaf_node >= hv->tree_base && leaf_node - hv->tree_base < hv->num_nodes) {
                    const ModeBHostNode &hn = hv->nodes[leaf_node - hv->tree_base];
                    c_U[0] = hn.center[0]; c_U[1] = hn.center[1]; c_U[2] = hn.center[2];
                } else {
                    const struct NODE *nop = &Nodes[leaf_node];
                    c_U[0] = (double) nop->center[0]; c_U[1] = (double) nop->center[1]; c_U[2] = (double) nop->center[2];
                }
                double best = INFINITY;
                int idx = 0;
                while(idx >= 0 && idx < n_top) {
                    const TopTreeWalkNode &tw = g_top_walk[(size_t) idx];
                    if(tw.leaf >= 0) {
                        if(DomainTask[tw.leaf] != ThisTask) {
                            const SourceReachRemoteLeafPrep &rp = prep.remote[(size_t) tw.leaf];
                            double s[3];
                            gx_extended_wrapped_separation(rp.center[0] - c_U[0], rp.center[1] - c_U[1], rp.center[2] - c_U[2],
                                                           rp.half_len, &s[0], &s[1], &s[2]);
                            double d = 0.0;
                            for(int k = 0; k < 3; k++) {
                                const double g = s[k] - rp.half_len;
                                if(g > d) {d = g;}
                            }
                            if(d < best) {
                                best = d;
                                if(best <= 0.0) {break;}
                            }
                        }
                        idx = tw.sib_rel;
                    } else {
                        const double h = (double) tw.half_enclose + max_extra_half;
                        double s[3];
                        gx_extended_wrapped_separation(tw.center[0] - c_U[0], tw.center[1] - c_U[1], tw.center[2] - c_U[2],
                                                       h, &s[0], &s[1], &s[2]);
                        double lb = 0.0;
                        for(int k = 0; k < 3; k++) {
                            const double g = s[k] - h;
                            if(g > lb) {lb = g;}
                        }
                        idx = (lb < best) ? tw.next_rel : tw.sib_rel;
                    }
                }
                if(!std::isfinite(best) || best <= 0.0) {
                    prep.own_d_center_to_remote_inf[(size_t) slot] = 0.0;
                } else {
                    const double eps = eps_base + 1.0e-12 * best;
                    prep.own_d_center_to_remote_inf[(size_t) slot] = (best > eps) ? (best - eps) : 0.0;
                }
            }
        }
    }
#endif
    prep.valid = 1;
}

int source_reach_map_split_prep_is_cached(unsigned int type_mask, double j_reach_scale)
{
    if(!g_valid || !g_split_prep_cache.valid) {return 0;}
    const uint64_t stale_now = __atomic_load_n(&g_stale_epoch, __ATOMIC_ACQUIRE);
    const uint64_t bound_now = mode_b_host_tree_bound_epoch();
    return (g_split_prep_cache.build_gen == g_build_gen &&
            g_split_prep_cache.stale_epoch == stale_now &&
            g_split_prep_cache.bound_epoch == bound_now &&
            g_split_prep_cache.ti_now == All.Ti_Current &&
            g_split_prep_cache.type_mask == type_mask &&
            g_split_prep_cache.j_reach_scale == j_reach_scale) ? 1 : 0;
}

const SourceReachSplitPrep &source_reach_map_get_split_prep(unsigned int type_mask, double j_reach_scale)
{
    const uint64_t stale_now = __atomic_load_n(&g_stale_epoch, __ATOMIC_ACQUIRE);
    const uint64_t bound_now = mode_b_host_tree_bound_epoch();
    if(g_split_prep_cache.valid &&
       g_split_prep_cache.build_gen == g_build_gen &&
       g_split_prep_cache.stale_epoch == stale_now &&
       g_split_prep_cache.bound_epoch == bound_now &&
       g_split_prep_cache.ti_now == All.Ti_Current &&
       g_split_prep_cache.type_mask == type_mask &&
       g_split_prep_cache.j_reach_scale == j_reach_scale)
    {
        return g_split_prep_cache.prep;
    }
    source_reach_map_build_split_prep(g_split_prep_cache.prep, type_mask, j_reach_scale);
    g_split_prep_cache.build_gen     = g_build_gen;
    g_split_prep_cache.stale_epoch   = __atomic_load_n(&g_stale_epoch, __ATOMIC_ACQUIRE);
    g_split_prep_cache.bound_epoch   = mode_b_host_tree_bound_epoch();
    g_split_prep_cache.ti_now        = All.Ti_Current;
    g_split_prep_cache.type_mask     = type_mask;
    g_split_prep_cache.j_reach_scale = j_reach_scale;
    g_split_prep_cache.valid         = g_split_prep_cache.prep.valid;
    return g_split_prep_cache.prep;
}

long long source_reach_map_own_recv_count(int query_leaf)
{
    if(query_leaf < 0 || query_leaf >= (int) g_own.size()) {return 0;}
    const OwnLeaf &own = g_own[(size_t) query_leaf];
    return own.recv_end - own.recv_first;
}

void source_reach_map_collect_j_side(const SourceReachSplitPrep &prep, int query_leaf, const double pos[3],
                                     std::vector<int> &out_leaves)
{
    if(!prep.valid || query_leaf < 0 || query_leaf >= (int) g_own.size()) {return;}
    const OwnLeaf &own = g_own[(size_t) query_leaf];
    for(long long idx = own.recv_first; idx < own.recv_end; idx++) {
        const SourceReachEntry &e = g_recv[(size_t) idx];
        const int leaf = e.t_leaf;
        const SourceReachRemoteLeafPrep &rp = prep.remote[(size_t) leaf];
        if(rp.fallback || !(rp.node_h > 0.0)) {continue;}
        const int hit = source_reach_entry_overlaps(e, rp.center, rp.widen, rp.growth, pos,
                                                    prep.type_mask, prep.j_reach_scale);
        if(hit == 0) {continue;}
        /* Gate every entry hit (and invalid-growth fallback) on the leaf's live symmetric node bound
         * so the exported set matches the full symmetric top-tree walk rather than over-exporting
         * due to SOURCE_REACH_RADIUS_MARGIN. */
        if(gx_extended_overlap_wrap_and_test(rp.center[0] - pos[0], rp.center[1] - pos[1], rp.center[2] - pos[2],
                                             rp.half_len, rp.half_len, rp.half_len, rp.node_h)) {
            out_leaves.push_back(leaf);
        }
    }
    for(int leaf : prep.fallback_leaves) {
        const SourceReachRemoteLeafPrep &rp = prep.remote[(size_t) leaf];
        if(!(rp.node_h > 0.0)) {continue;}
        if(gx_extended_overlap_wrap_and_test(rp.center[0] - pos[0], rp.center[1] - pos[1], rp.center[2] - pos[2],
                                             rp.half_len, rp.half_len, rp.half_len, rp.node_h)) {
            out_leaves.push_back(leaf);
        }
    }
}

int source_reach_map_mark_stale(int leaf)
{
    if(leaf < 0 || leaf >= (int) g_stale.size()) {return 0;}
    if(__atomic_exchange_n(&g_stale[leaf], (unsigned char) 1, __ATOMIC_RELAXED) == 0) {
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
