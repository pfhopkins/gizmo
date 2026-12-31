#ifndef GIZMO_GPU_LET_SELECT_H
#define GIZMO_GPU_LET_SELECT_H

#include <cfloat>
#include "gravtree_opening.h"

constexpr int gpu_let_source_depth = 96;
constexpr int gpu_let_bucket_size = TREE_LEAF_BUCKET_SIZE > 1 ? TREE_LEAF_BUCKET_SIZE : 1;
constexpr int gpu_let_child_visits = 8 * gpu_let_bucket_size + 8;
constexpr int gpu_let_test_stripes = 32;

struct GpuLetSourceQuery {
    double cen[3], com[3], len, mass, soft;
    int n_sink;
};

struct GpuLetBoundDistances {double lower[3];};

struct GpuLetTask {
    int source;
    union {int parent_task; int sibling;};
    int run;
    union {int hint_leaf; int base_record;};
    int first_child, aux, records;
    uint16_t children, own;
};
static_assert(sizeof(GpuLetTask) == 32 && gpu_let_child_visits < UINT16_MAX, "LET task layout");

struct GpuLetRoot {
    int run, first_child, children, records;
};

struct GpuLetDiagnostics {
    int malformed, invalid, kicked;
    uint64_t malformed_count, invalid_count, kicked_count;
};

struct GpuLetQueryStats {
    unsigned tests = 0;
    KOKKOS_INLINE_FUNCTION void opening() {++tests;}
};

template<class T>
KOKKOS_INLINE_FUNCTION T gpu_let_max(T a, T b) {return a < b ? b : a;}

KOKKOS_INLINE_FUNCTION bool gpu_let_bounds_enabled(const GpuLetPackInput &in, double len)
{
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
    return in.bounds_enabled && len < in.cover_half_limit;
#else
    (void) in;
    (void) len;
    return true;
#endif
}

KOKKOS_INLINE_FUNCTION bool gpu_let_bound_distances(const GpuLetPackInput &in, const LETSourceBounds &b,
                                                    const LETCoverNode &c, GpuLetBoundDistances &result,
                                                    bool cover_descendants = false)
{
    if((!in.bounds_enabled || b.max_len >= in.cover_half_limit) || !(b.half >= 0 && b.half < 1e50 &&
       b.max_len >= 0 && b.max_len < 1e50 && b.max_mass >= 0 && b.max_mass < 1e50 &&
       b.max_soft >= 0 && b.max_soft < 1e50 && c.aold_min >= 0 && c.aold_min < 1e50 &&
       c.min_soft >= 0 && c.max_soft >= c.min_soft && c.max_soft < 1e50)) {return false;}
    double delta[3] = {b.cen[0] - c.cen[0], b.cen[1] - c.cen[1], b.cen[2] - c.cen[2]};
    gravity_box_nearest_image(delta[0], delta[1], delta[2], -1);
    for(int d = 0; d < 3; d++) {
        const double scale = fabs(b.cen[d]) + fabs(c.cen[d]) + c.half[d] + b.half;
        if(!(scale < 1e50 && c.half[d] >= 0)) {return false;}
        const double wrap_scale = in.periodic_half[d] == DBL_MAX ? 0.0 : in.periodic_half[d];
        const double radius = b.half + 32 * DBL_EPSILON * (scale + wrap_scale) + DBL_MIN;
        const double dist = fabs(delta[d]) - c.half[d];
        const double cover_radius = cover_descendants ? c.half[d] : 0.0;
        if(!(fabs(b.cen[d] - c.cen[d]) + radius + cover_radius <= 3 * in.periodic_half[d])) {return false;}
        result.lower[d] = gpu_let_max(0.0, dist - radius);
    }
    return true;
}

template<class Writer>
KOKKOS_INLINE_FUNCTION bool gpu_let_bound_opens(const GpuLetPackInput &in, Writer &writer,
                                                 const LETCoverNode &c, const double dist[3],
                                                 double len, double mass, double soft, int n_sink)
{
    writer.opening();
    return gravtree_open_decision_from_distances(dist[0]*dist[0] + dist[1]*dist[1] + dist[2]*dist[2],
        dist[0], dist[1], dist[2], c.max_soft, c.min_soft, c.aold_min, c.has_sink ? 5 : 0,
        len, mass, soft, in.rcut, in.rcut2, n_sink, in.first_step) == GRAV_OPEN_NODE;
}

template<class Writer>
KOKKOS_INLINE_FUNCTION bool gpu_let_exact_opens(const GpuLetPackInput &in, Writer &writer,
                                                 const LETCoverNode &c, const GpuLetSourceQuery &q)
{
    writer.opening();
    return gravtree_open_decision_cell_ch(q.cen[0], q.cen[1], q.cen[2], q.com[0], q.com[1], q.com[2],
        q.len, q.mass, q.soft, q.n_sink, c.cen, c.half, c.max_soft, c.min_soft, c.aold_min, c.has_sink,
        in.rcut, in.rcut2, in.first_step) == GRAV_OPEN_NODE;
}

/* A closed envelope proves every descendant leaf is closed. The opening
 * scalars are exact subtree extrema. Pad the box for both the parent and
 * leaf midpoint/half-width rounding and for the distance arithmetic. */
KOKKOS_INLINE_FUNCTION bool gpu_let_cover_may_open(const GpuLetPackInput &in, GpuLetQueryStats &stats,
                                                  LETCoverNode c, const GpuLetSourceQuery &q)
{
    if(!in.bounds_enabled || !(c.aold_min >= 0 && c.aold_min < 1e50 &&
       c.min_soft >= 0 && c.max_soft >= c.min_soft && c.max_soft < 1e50)) {return true;}
    for(int d = 0; d < 3; ++d) {
        const double half_period = in.periodic_half[d];
        const double center_dist = fabs(q.cen[d] - c.cen[d]);
        const double com_dist = fabs(q.com[d] - c.cen[d]);
        const double scale = fabs(c.cen[d]) + c.half[d] + fabs(q.cen[d]) + fabs(q.com[d])
            + (half_period == DBL_MAX ? 0.0 : half_period);
        if(!(scale < 1e50 && c.half[d] >= 0)) {return true;}
        c.half[d] += 16.0 * DBL_EPSILON * scale + 1e-30;
        /* The exact predicate uses one wrap. Inside this interval it
         * agrees with the nearest-image metric for all descendants. */
        if(!(gpu_let_max(center_dist, com_dist) + c.half[d] <= 3.0 * half_period)) {return true;}
    }
    return gpu_let_exact_opens(in, stats, c, q);
}

/* Each lane contributes a variable-length child group. Weighted ballots give
 * a prefix even for a partial wave, and the first active lane reserves its span. */
KOKKOS_INLINE_FUNCTION uint32_t gpu_let_reserve(uint32_t *cursor, unsigned count)
{
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#if defined(__HIP_DEVICE_COMPILE__)
    const uint64_t active = __ballot(1);
    const unsigned lane = __lane_id();
#else
    const unsigned active = __activemask();
    unsigned lane = 0;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
#endif
#if defined(__HIP_DEVICE_COMPILE__)
    if(!__ballot(count != 0)) {return 0;}
#else
    if(!__ballot_sync(active, count != 0)) {return 0;}
#endif
    const uint64_t lower = (uint64_t(1) << lane) - 1;
    const int leader = __ffsll(static_cast<unsigned long long>(active)) - 1;
    unsigned prefix = 0, total = 0;
    for(unsigned bit = 1; bit <= gpu_let_child_visits; bit <<= 1) {
#if defined(__HIP_DEVICE_COMPILE__)
        const uint64_t mask = __ballot(count & bit);
#else
        const uint64_t mask = __ballot_sync(active, count & bit);
#endif
        prefix += bit * __popcll(mask & lower);
        total += bit * __popcll(mask);
    }
    if(!total) {return 0;}
    uint32_t start = 0;
    if(static_cast<int>(lane) == leader) {start = Kokkos::atomic_fetch_add(cursor, total);}
#if defined(__HIP_DEVICE_COMPILE__)
    start = __shfl(start, leader);
#else
    start = __shfl_sync(active, start, leader);
#endif
    return start + prefix;
#else
    return count ? Kokkos::atomic_fetch_add(cursor, count) : 0;
#endif
}

/* Compact 96-byte AoS device view of the native spatial cover.
 * Child and escape indices are peer-local. */
struct GpuLetCoverViews {
    const GpuLetCoverNode *nodes;

    KOKKOS_INLINE_FUNCTION int escape(int i) const {return nodes[i].escape;}

    KOKKOS_INLINE_FUNCTION LETCoverNode node(int i) const
    {
        const GpuLetCoverNode &s = nodes[i];
        LETCoverNode c;
        for(int d = 0; d < 3; ++d) {
            c.cen[d] = s.cen[d];
            c.half[d] = s.half[d];
        }
        c.max_soft = s.max_soft;
        c.min_soft = s.min_soft;
        c.aold_min = s.aold_min;
        c.c0 = s.c0;
        c.c1 = -1;
        c.has_sink = s.has_sink;
        return c;
    }

    KOKKOS_INLINE_FUNCTION LETCoverNode node_with_escape(int i, int &esc_out) const
    {
        const GpuLetCoverNode &s = nodes[i];
        LETCoverNode c;
        for(int d = 0; d < 3; ++d) {
            c.cen[d] = s.cen[d];
            c.half[d] = s.half[d];
        }
        c.max_soft = s.max_soft;
        c.min_soft = s.min_soft;
        c.aold_min = s.aold_min;
        c.c0 = s.c0;
        c.c1 = -1;
        c.has_sink = s.has_sink;
        esc_out = s.escape;
        return c;
    }
};

struct GpuLetFrontierSelect {
    GpuLetPackInput in;
    GpuLetSource src;
    GpuLetTask *tasks;
    GpuLetCoverViews cover;
    int *replay;
    uint64_t *tests;
    GpuLetDiagnostics *diag;
    uint32_t *cursor;
    int capacity;

    KOKKOS_INLINE_FUNCTION void fail(int peer, int reason) const
    {
        Kokkos::atomic_fetch_or(replay + peer, reason);
    }

    KOKKOS_INLINE_FUNCTION void tally(int run, int lane, GpuLetQueryStats stats) const
    {
        if(stats.tests) {
            Kokkos::atomic_add(tests + size_t(run) * gpu_let_test_stripes + (lane % gpu_let_test_stripes),
                               uint64_t(stats.tests));
        }
    }

    KOKKOS_INLINE_FUNCTION double widen(double len, double vmax) const
    {
        return in.lifetime_dti <= 0 ? len : len + TREE_NODE_WIDENING_DELTA(vmax, in.lifetime_drift);
    }

    KOKKOS_INLINE_FUNCTION GpuLetSourceQuery node_query(int i) const
    {
        const auto &t = src.tree;
        GpuLetSourceQuery q;
        for(int d = 0; d < 3; d++) {
            q.cen[d] = t.center[i][d];
            q.com[d] = t.s[i][d];
        }
        q.len = widen(t.len[i], t.vmax[i]);
        q.mass = t.mass[i];
        q.soft = t.maxsoft[i];
        q.n_sink = 0;
#if (defined(SINGLE_STAR_TIMESTEPPING) || defined(SINGLE_STAR_FIND_BINARIES)) && defined(SINGLE_STAR_DIRECT_GRAVITY_RADIUS)
        q.n_sink = t.N_SINK[i];
#endif
        return q;
    }

    KOKKOS_INLINE_FUNCTION bool range_closed(const GpuLetPeerCover &peer, const LETSourceBounds &b,
                                             GpuLetQueryStats &stats, bool stub = false) const
    {
        if(peer.spatial_count <= 0) {return true;}
        if(peer.max_depth >= 62 || !gpu_let_bounds_enabled(in, b.max_len)) {return false;}
        for(int ci = 0, budget = 16; ci >= 0; ) {
            if(--budget < 0) {return false;}
            int esc = -1;
            const auto c = stub ? peer.root : cover.node_with_escape(peer.offset + ci, esc);
            GpuLetBoundDistances dist;
            /* Check the single-wrap limit for descendants of any non-leaf node (including multi-leaf lazy stubs). */
            if(!gpu_let_bound_distances(in, b, c, dist, /*bound_cover_descendants=*/(c.c0 != -1))) {return false;}
            if(!gpu_let_bound_opens(in, stats, c, dist.lower, b.max_len, b.max_mass, b.max_soft, b.has_sink)) {
                if(stub) {return true;}
                ci = esc;
            } else {
                if(stub || c.c0 < 0) {return false;}
                ci = c.c0;
            }
        }
        return true;
    }

    KOKKOS_INLINE_FUNCTION bool top_range_closed(const GpuLetRun &run, int top,
                                                  GpuLetQueryStats &stats) const
    {
        if(!(run.flags & GpuLetRunRange)) {return false;}
        const auto &peer = in.peers[run.peer];
        const bool stub = (run.flags & GpuLetRunLazy) && peer.spatial_count == 1;
        int lo = 0, hi = in.ntop, index = 0;
        while(hi - lo > 1) {
            const auto &range = in.ranges[index];
            if(range.can_prune && range_closed(peer, range.bounds, stats, stub)) {return true;}
            const int mid = lo + (hi - lo) / 2;
            if(top < mid) {hi = mid; ++index;}
            else {index += 2 * (mid - lo); lo = mid;}
        }
        return false;
    }

    KOKKOS_INLINE_FUNCTION int parent_node(int parent_task) const
    {
        return parent_task < 0 ? ~parent_task : tasks[parent_task].source;
    }

    KOKKOS_INLINE_FUNCTION bool root_may_open(const GpuLetPeerCover &peer, const GpuLetSourceQuery &q,
                                              GpuLetQueryStats &stats) const
    {
        return (peer.root.c0 != -1) ? gpu_let_cover_may_open(in, stats, peer.root, q)
                                    : gpu_let_exact_opens(in, stats, peer.root, q);
    }

    /* Sound BVH traversal: internal cover nodes (and multi-leaf lazy stubs with c0 == -2)
     * use gpu_let_cover_may_open() (with source-dependent FP rounding pad and periodic
     * single-wrap guard) while leaf nodes (c0 == -1) use gpu_let_exact_opens(). Because
     * every internal node is a mathematically sound superset of its descendant leaves,
     * opener() == -1 provably certifies that no cover leaf opens q and the open decision
     * is independent of hint_leaf (no hint ancestor re-walk or certify_close pass needed). */
    KOKKOS_INLINE_FUNCTION int opener(const GpuLetRun &run, const GpuLetSourceQuery &q,
                                      int hint, bool maybe_lazy, GpuLetQueryStats &stats) const
    {
        const auto &peer = in.peers[run.peer];
        if(!peer.spatial_count) {return -1;}
        if((run.flags & GpuLetRunLazy) && peer.spatial_count == 1) {
            return root_may_open(peer, q, stats) ? 0 : -1;
        }

        if(hint >= 0 && peer.spatial_count > 1 && gpu_let_exact_opens(in, stats, cover.node(peer.offset + hint), q)) {
            if(maybe_lazy && !root_may_open(peer, q, stats)) {fail(run.peer, GpuLetReplayLazy);}
            return hint;
        }

        for(int ci = 0; ci >= 0; ) {
            int esc = -1;
            const auto c = cover.node_with_escape(peer.offset + ci, esc);
            const bool opens = (c.c0 >= 0) ? gpu_let_cover_may_open(in, stats, c, q)
                                           : gpu_let_exact_opens(in, stats, c, q);
            if(!opens) {ci = esc; continue;}
            if(c.c0 >= 0) {ci = c.c0; continue;}
            if(maybe_lazy && !root_may_open(peer, q, stats)) {fail(run.peer, GpuLetReplayLazy);}
            return ci;
        }
        return -1;
    }

#if TREE_LEAF_BUCKET_SIZE > 1
    KOKKOS_INLINE_FUNCTION int bucket_query(int p, int parent, GpuLetSourceQuery &q) const
    {
        const auto &t = src.tree;
        int slot, boundary;
        const int n = src.bucket_members(parent, p, t.sibling[parent - in.node_base], slot, boundary, nullptr);
        if(n < 2) {return n;}
        bool outside = false;
        for(int m = 0, member = p; m < n; ++m, member = t.nextnode_aux[member]) {
            outside |= src.bucket_member_outside(parent, slot, member);
        }
        double len, vmax;
        Vec3<double> com;
        src.bucket_geometry(parent, slot, outside, q.cen, len);
        src.bucket_opening(p, n, q.cen, com, q.mass, q.soft, vmax, q.n_sink);
        for(int d = 0; d < 3; ++d) {q.com[d] = com[d];}
        q.len = widen(len, vmax);
        return n;
    }
#endif

    /* The CPU's parent hint can open a leaf directly after its ancestor
     * rejects the query. On exact misses, prove no possible parent opener
     * does so. The parent query bounds the set of inherited leaf identities.
     * A single ambiguous decision invalidates the whole peer before ordering. */
    KOKKOS_INLINE_FUNCTION void certify_close(int index) const
    {
        const auto &task = tasks[index];
        const auto &run = in.runs[task.run];
        const auto &peer = in.peers[run.peer];
        if(task.hint_leaf < 0 || peer.spatial_count <= 1 || Kokkos::atomic_load(replay + run.peer)) {return;}
        GpuLetSourceQuery q;
        if(task.source >= 0) {
            if(task.aux != LET_LEAF_TAG_TRUNCATED_AGGREGATE) {return;}
            q = node_query(task.source - in.node_base);
        } else {
#if TREE_LEAF_BUCKET_SIZE > 1
            if(task.aux < 0 || bucket_query(~task.source, task.aux, q) < 2) {return;}
#else
            return;
#endif
        }
        GpuLetQueryStats stats;
        if(gpu_let_exact_opens(in, stats, cover.node(peer.offset + task.hint_leaf), q)) {
            fail(run.peer, GpuLetReplayHint);
        } else {
            /* The range proof can certify all leaves closed in one query
             * around just the source COM and geometric center. */
            LETSourceBounds b = {{q.cen[0], q.cen[1], q.cen[2]}, 0, q.len, q.len, q.mass, q.soft, q.n_sink > 0};
            for(int d = 0; d < 3; ++d) {
                const double offset = fabs(q.com[d] - q.cen[d]);
                b.half = offset < 1e50 ? gpu_let_max(b.half, offset) : DBL_MAX;
            }
            if(!range_closed(peer, b, stats)) {
                const int parent = parent_node(task.parent_task) - in.node_base;
                constexpr int max_cert_visits = 256;
                int visits = 0;
                for(int ci = 0; ci >= 0; ) {
                    if(++visits > max_cert_visits) {
                        fail(run.peer, GpuLetReplayHint);
                        break;
                    }
                    const int i = peer.offset + ci;
                    int esc = -1;
                    const auto c = cover.node_with_escape(i, esc);
                    if(c.c0 >= 0) {
                        if(gpu_let_cover_may_open(in, stats, c, q)) {ci = c.c0; continue;}
                    } else if(ci != task.hint_leaf && gpu_let_exact_opens(in, stats, c, q) &&
                              gpu_let_exact_opens(in, stats, c, node_query(parent))) {
                        fail(run.peer, GpuLetReplayHint);
                        break;
                    }
                    ci = esc;
                }
            }
        }
        tally(task.run, index, stats);
    }

    KOKKOS_INLINE_FUNCTION void invalid(int child) const
    {
        Kokkos::atomic_min(&diag->invalid, child);
        Kokkos::atomic_inc(&diag->invalid_count);
    }

    /* Walk direct logical children in the same successor order as CPU DFS.
     * suns_backup identifies where a particle bucket ends. A null output
     * counts children before the wave reserves their consecutive slots. */
    KOKKOS_INLINE_FUNCTION int children(int parent, int run, int hint, GpuLetTask *out = nullptr, int parent_task = 0) const
    {
        const auto &t = src.tree;
        const int i = parent - in.node_base, term = t.sibling[i];
        int child = t.nextnode[i], n = 0;
        for(int visits = 0; child != term && child >= 0; ++visits) {
            if(visits == gpu_let_child_visits) {fail(in.runs[run].peer, GpuLetReplayTopology); return 0;}
            int next, id = child;
            if(child < in.particle_slots) {
                if(!src.is_particle(child) || child >= t.nextnode_aux_size) {invalid(child); return 0;}
                next = t.nextnode_aux[child];
#if TREE_LEAF_BUCKET_SIZE > 1
                int slot, boundary;
                const int members = src.bucket_members(parent, child, term, slot, boundary, nullptr);
                if(members < 0) {invalid(child); return 0;}
                if(members > 1) {next = boundary;}
#endif
                id = ~child;
            } else if(src.is_node(child)) {
                const int ci = child - in.node_base;
                next = t.sibling[ci];
                if(t.N_part[ci] <= 0 && t.mass[ci] <= 0) {
                    child = next;
                    continue;
                }
            } else {
                const int64_t pseudo = int64_t(child) - in.node_base - in.max_nodes - in.max_foreign;
                if(pseudo < 0) {fail(in.runs[run].peer, GpuLetReplayTopology); return 0;}
                const int64_t index = in.particle_slots + pseudo;
                if(index >= t.nextnode_aux_size) {invalid(child); return 0;}
                child = t.nextnode_aux[index];
                continue;
            }
            if(out) {out[n] = {id, parent_task, run, hint, 0, 0, 0, 0, 0};}
            ++n;
            child = next;
        }
        if(n && child != term && term >= 0) {fail(in.runs[run].peer, GpuLetReplayTopology); return 0;}
        return n;
    }

    KOKKOS_INLINE_FUNCTION void seed(int index, int run_id, int top, GpuLetRoot &root,
                                     const uint8_t *top_pruned = nullptr) const
    {
        const auto &run = in.runs[run_id];
        const auto &peer = in.peers[run.peer];
        const int node = in.top[top].node;
        int count = 0, hint = -1;
        GpuLetQueryStats stats;
        if(peer.max_depth >= 62) {
            fail(run.peer, GpuLetReplayDepth);
        } else if(!src.is_node(node)) {
            invalid(node);
        } else if(!(top_pruned ? (top_pruned[index] != 0) : top_range_closed(run, top, stats))) {
            const int i = node - in.node_base;
            if(src.tree.N_part[i] <= 0 && src.tree.mass[i] <= 0) {
                count = 0;
            } else if((src.tree.bitflags[i] & (1u << BITFLAG_MULTIPLEPARTICLES)) && src.tree.mass[i] > 0) {
                hint = opener(run, node_query(i), -1, run.flags & GpuLetRunLazy, stats);
                if(hint >= 0) {count = children(node, run_id, hint);}
            } else {
                count = children(node, run_id, hint);
            }
        }
        tally(run_id, index, stats);
        const uint64_t first = gpu_let_reserve(cursor, count);
        root = {run_id, 0, 0, 0};
        if(count && first + count <= uint64_t(capacity)) {
            root.first_child = int(first);
            root.children = count;
            children(node, run_id, hint, tasks + first, ~node);
        }
    }

    KOKKOS_INLINE_FUNCTION void classify(int index, int level, int next_begin) const
    {
        auto &task = tasks[index];
        const auto &run = in.runs[task.run];
        const auto &t = src.tree;
        int children_count = 0, hint = -1, own = 1, aux = -1;
        GpuLetQueryStats stats;
        /* Without an opening query at the top (massless or singleton), the
         * original run can still be lazy. Carry this possibility independently
         * of whether a deeper speculative query finds an opener. */
        const bool maybe_lazy = (run.flags & GpuLetRunLazy) && task.hint_leaf < 0;
        const int inherited = task.hint_leaf;
        if(Kokkos::atomic_load(replay + run.peer) == 0) {
            GpuLetSourceQuery q;
            int members = 0;
            bool query = false;
            if(task.source >= 0) {
                const int i = task.source - in.node_base;
                const auto flags = t.bitflags[i];
                if(flags & (1u << BITFLAG_NODEHASBEENKICKED)) {
                    Kokkos::atomic_min(&diag->kicked, task.source);
                    Kokkos::atomic_inc(&diag->kicked_count);
                }
                if(flags & (1u << BITFLAG_MULTIPLEPARTICLES)) {
                    q = node_query(i);
                    query = true;
                } else {
                    aux = LET_LEAF_TAG_REAL_LEAF;
                    if(!src.is_particle(t.nextnode[i])) {
                        Kokkos::atomic_min(&diag->malformed, task.source);
                        Kokkos::atomic_inc(&diag->malformed_count);
                    }
                }
            }
#if TREE_LEAF_BUCKET_SIZE > 1
            else {
                members = bucket_query(~task.source, parent_node(task.parent_task), q);
                query = members > 1;
            }
#endif
            if(query) {
                hint = opener(run, q, inherited, maybe_lazy, stats);
                if(task.source >= 0) {
                    aux = LET_LEAF_TAG_TRUNCATED_AGGREGATE;
                    if(hint >= 0) {
                        children_count = children(task.source, task.run, hint);
                        aux = children_count ? LET_LEAF_TAG_NODE : LET_LEAF_TAG_UNSHIPPABLE_SUBTREE;
                    }
                } else {
                    if(hint >= 0) {own = members;}
                    else {aux = parent_node(task.parent_task);}
                }
            }
        }
        if(children_count && level + 1 >= gpu_let_source_depth) {
            fail(run.peer, GpuLetReplayTopology);
            children_count = 0;
        }
        tally(task.run, index, stats);
        const uint64_t first = uint64_t(next_begin) + gpu_let_reserve(cursor, children_count);
        task.aux = aux;
        task.own = own;
        task.children = 0;
        if(children_count && first + children_count <= uint64_t(capacity)) {
            task.first_child = int(first);
            task.children = children_count;
            /* If this query opened despite a possibly lazy cover, it also
             * passed the stub and any genuine CPU path has materialized it. */
            children(task.source, task.run, hint, tasks + first, index);
        }
    }
};

#endif /* GIZMO_GPU_LET_SELECT_H */
