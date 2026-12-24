/* gpu_force_drift.cc
 *
 * GPU pre-walk drift kernel: replaces the CPU host loop in
 * gpu_gravtree_walk_primary that called force_drift_node + mark_dirty for
 * every node with stale Ti_current.  This kernel:
 *   - mutates Nodes[]/Extnodes[] (UVM AoS) directly inside a Kokkos kernel,
 *   - mirrors the same fields into the SoA used by the GPU walk,
 *   - has zero CPU-side AoS->SoA reseed (the entire dirty_[]/seed_dirty_/
 *     seed_node_/mark_dirty machinery is retired by this commit).
 *
 * Drift factor: the same interpolator the host uses (core/timestep_functions.h).
 * Non-cosmological is a trivial closed form; cosmological reads a SharedSpace mirror
 * of DriftTable and GravKickTable, refreshed from the host on each top-level call.
 * The mirror is 2 x DRIFT_TABLE_LENGTH doubles so the refresh cost is in the noise.
 *
 * Device sweeps and device-only lists evaluate the node dilation directly.
 * The legacy subset entry retains its host-accessible list contract.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <new>
#include <type_traits>
#include <memory>

#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "gpu_topology_finalize.h"
#include "../mesh/mode_b_local_walker.h"
#include "../mesh/source_reach_map.h"
#include "../core/timestep_functions.h"
#include "../declarations/gpu_error_check.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "../system/gpu_particles_arena.h"
#include "gpu_gravity_tree.h"
#include "gpu_topology_finalize.h"    /* gizmo_gpu_prefetch_shared_to_device */
#include "forcetree.h"
#include "gravtree_moment_kernel.h"   /* the shared node-motion arithmetic */


/* --- Drift/GravKick table mirror (cosmological only) ---------------------
 * The storage is per-TU because a device symbol cannot be shared between
 * translation units without relocatable device code; the allocate-and-fill policy
 * lives in the arena so this path and the batched particle drift build the view the
 * same way. See drift_kick_table_mirror_refresh. */
static double *drift_kick_table_dev_ = NULL;   /* SharedSpace, 2 * DRIFT_TABLE_LENGTH doubles */
static int *list_index_outside_mirror_dev_ = NULL;   /* SharedSpace, one flag for gpu_device_node_list_bring_current */
static int *node_bound_invalid_dev_ = NULL;          /* SharedSpace, one flag: a node's kernel-length bounds could not be grown */

/* The flag the device venues raise when node_hmax_drift meets an invalid input, cleared for a launch. */
static int *node_bound_invalid_flag(void)
{
    if(!node_bound_invalid_dev_) {node_bound_invalid_dev_ = (int *) gizmo_gpu_alloc_shared(sizeof(int), "node_bound_invalid_flag");}
    if(node_bound_invalid_dev_) {*node_bound_invalid_dev_ = 0;}
    return node_bound_invalid_dev_;
}
static void node_bound_invalid_report(const int *flag, const char *venue)
{
    if(flag && *flag) {printf("Task=%d %s: a node's kernel-length bounds could not be grown (invalid divVmax or interval); set to the ceiling\n", ThisTask, venue); fflush(stdout); endrun(90000104);}
}

/* Routing needs the undilated box length only. Its geometric center is
 * fixed, and pending kicks do not change vmax or the box. Use the host
 * predictor arithmetic with outward rounding for stale bounds. */
template <typename Center>
static KOKKOS_INLINE_FUNCTION uint64_t sender_routing_node(
    GxSenderRoutingNode &out, const Center &center, double len, double vmax,
    integertime ti, integertime now, const DriftKickTableView &tables,
    unsigned int flags, int next, int sibling, int base, int count,
    int foreign_base, int pseudo_base)
{
    constexpr uint64_t kInvalidBit = (1ULL << 32);
    if(!(flags & (1u << BITFLAG_TOPLEVEL)) || ti < 0 || ti > now) {return kInvalidBit;}
    const bool internal = (flags & (1u << BITFLAG_INTERNAL_TOPLEVEL)) != 0;
    /* Match the host's foreign-child skip. Any other escape from the compact
     * topology (including a pseudo transition outside a leaf cut) declines
     * the certificate. The host can handle those layouts using its full walk. */
    if(!internal || (next >= foreign_base && next < pseudo_base)) {next = sibling;}
    if((next >= 0 && (next < base || next - base >= count)) ||
       (sibling >= 0 && (sibling < base || sibling - base >= count))) {return kInvalidBit;}
    uint64_t dilated = 0ULL;
    if(ti != now) {
        const double delta = motion_bound_widening(vmax, ti, now, &tables);
        if(!motion_bound_widening_is_valid(delta)) {return kInvalidBit;}
        if(delta > len) {dilated = 1ULL;}
        len += delta;
    }
    if(!(len >= 0.0 && len < 1.e30)) {return kInvalidBit;}
    for(int d = 0; d < 3; ++d) {out.center[d] = (double)center[d];}
    out.len = (MyFloat)len;
    if(ti != now) {
        const double max_center = fmax(fabs(out.center[0]), fmax(fabs(out.center[1]), fabs(out.center[2])));
        const MyFloat padded = (MyFloat)(len + 4.0 * DBL_EPSILON * (len + max_center));
        /* Round outward in storage precision as well. A double-only pad can
         * disappear at a MyFloat rounding boundary. */
        out.len = nextafter(padded, INFINITY);
    }
    out.child = internal ? (next >= 0 ? next - base : -1) : GX_SENDER_TOP_LEAF;
    out.sibling = sibling >= 0 ? sibling - base : -1;
    return dilated;
}

extern "C" int gpu_build_sender_routing_nodes(GxSenderRoutingNode *out, int count)
{
    if(!out || count <= 0 || count != NTopnodes || count > Numnodestree) {return 1;}
    const int base = All.TreeNodeIndexBase, foreign = base + MaxNodes, pseudo = foreign + MaxForeignNodes;
    const integertime now = All.Ti_Current;
    const bool retired = gpu_gravity_tree_host_aos_stale();
    const bool device_aos = gpu_tree_node_arrays_on_device();
    const auto *hv = mode_b_host_tree_view_if_ready();
    const bool host_view = hv && hv->tree_base == base && hv->num_nodes >= count;
    const auto *nodes = Nodes_base;
    const auto *ext = Extnodes_base;
    using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    using DeviceNodes = Kokkos::View<GxSenderRoutingNode *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged>;
    uint64_t stat = 0ULL;
    auto too_stale_or_invalid = [count](uint64_t s) -> int {
        const uint64_t invalid = s >> 32;
        const uint64_t dilated = s & 0xffffffffULL;
        return (invalid != 0ULL || dilated * 20ULL > (uint64_t)count) ? 1 : 0;
    };
    if(host_view || (!retired && !device_aos)) {
        if(!host_view && (!nodes || !ext)) {return 1;}
        const auto tables = drift_kick_table_view_host();
        std::unique_ptr<GxSenderRoutingNode[]> packed(new GxSenderRoutingNode[count]);
#ifdef _OPENMP
#pragma omp parallel for reduction(+:stat) schedule(static) if(count >= 8192)
#endif
        for(int k = 0; k < count; ++k) {
            if(host_view) {
                const auto &n = hv->nodes[k];
                stat += sender_routing_node(packed[k], n.center, n.len, n.vmax, n.ti_current, now, tables,
                                            n.bitflags, n.nextnode, n.sibling, base, count, foreign, pseudo);
            } else {
                const auto &n = nodes[k];
                stat += sender_routing_node(packed[k], n.center, n.len, ext[k].vmax, n.Ti_current, now, tables,
                                            n.u.d.bitflags, n.u.d.nextnode, n.u.d.sibling, base, count, foreign, pseudo);
            }
        }
        const int bad = too_stale_or_invalid(stat);
        if(!bad) {
            using HostNodes = Kokkos::View<const GxSenderRoutingNode *, Kokkos::HostSpace, Unmanaged>;
            Kokkos::deep_copy(DeviceNodes(out, count), HostNodes(packed.get(), count));
        }
        return bad;
    }
    const auto *m = gpu_gravity_tree_soa();
    if(retired && (!gpu_gravity_tree_valid() || !m || count > gpu_gravity_tree_capacity() ||
                   !m->center || !m->len || !m->vmax || !m->node_ti ||
                   !m->bitflags || !m->nextnode || !m->sibling)) {return 1;}
    if(!retired && (!nodes || !ext)) {return 1;}
    DriftKickTableView tables{};
    if(drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &tables, /*stop_on_oom=*/false) != 0) {return 1;}
    const auto soa = retired ? *m : gpu_gravity_tree_soa_t{};
    Kokkos::parallel_reduce("gx_sender_routing_nodes", count, KOKKOS_LAMBDA(int k, uint64_t &acc) {
        if(retired) {
            acc += sender_routing_node(out[k], soa.center[k], soa.len[k], soa.vmax[k],
                                       soa.node_ti[k], now, tables, soa.bitflags[k],
                                       soa.nextnode[k], soa.sibling[k], base, count, foreign, pseudo);
        } else {
            const auto &n = nodes[k];
            acc += sender_routing_node(out[k], n.center, n.len, ext[k].vmax, n.Ti_current,
                                       now, tables, n.u.d.bitflags, n.u.d.nextnode, n.u.d.sibling,
                                       base, count, foreign, pseudo);
        }
    }, Kokkos::Sum<uint64_t>(stat));
    const int error = gizmo_gpu_check_last_error("gx_sender_routing_nodes", count, -1, false);
    return too_stale_or_invalid(stat) || error;
}

KOKKOS_INLINE_FUNCTION
static bool gx_sender_eval_remote_leaf_bound(double cx, double cy, double cz,
                                             double len_now, double vmax, double divvmax,
                                             integertime node_ti, const double hmax_pt[6],
                                             integertime now, const DriftKickTableView &tables,
                                             unsigned int type_mask, double j_reach_scale,
                                             double max_kr, SourceReachRemoteLeafPrep &rp)
{
    rp = SourceReachRemoteLeafPrep{};
    rp.center[0] = cx;
    rp.center[1] = cy;
    rp.center[2] = cz;
    if(node_ti < 0 || node_ti > now) {return false;}
    double dt_widen = 0.0;
    if(node_ti != now) {
        dt_widen = get_drift_factor_impl(node_ti, now, 1.0, &tables);
        if(!isfinite(dt_widen) || dt_widen < 0.0) {return false;}
        len_now = (double)(MyFloat)(len_now + TREE_NODE_WIDENING_DELTA(vmax, dt_widen));
    }
    const double divv_eff = (node_ti != now) ? divvmax : 0.0;
    double rmax = 0.0;
    int invalid = (!isfinite(cx) || !isfinite(cy) || !isfinite(cz)) ? 1 : 0;
    for(int t = 0; t < 6; ++t) {
        if(!(type_mask & (1u << t))) {continue;}
        double v = hmax_pt[t];
        if(!(v >= 0.0)) {invalid = 1; v = max_kr;}
        else if(node_ti != now) {
#if defined(GENERAL_RELATIVITY) && (HYDRO_FIX_MESH_MOTION > 0)
            if(t == 0 && v > 0.0 && v < max_kr) {v = (double)(MyFloat)max_kr;}
            else
#endif
            if(v > 0.0) {v = (double)(MyFloat)aggregate_radius_bound(v, divv_eff, dt_widen, max_kr, &invalid);}
        }
        if(v > rmax) {rmax = v;}
    }
    const double scaled_h = rmax * (1.0 + MODE_B_NODE_H_SLACK) * j_reach_scale;
    if(invalid || !(len_now >= 0.0 && len_now < 1.e30) || !isfinite(rmax) || !isfinite(scaled_h)) {
        return false;
    }
    rp.half_len = 0.5 * len_now;
    rp.node_h = scaled_h;
    return true;
}

extern "C" int gpu_build_sender_remote_leaves(SourceReachRemoteLeafPrep *out_remote,
                                              unsigned char *out_fb_flag,
                                              const int *leaf_node_off_dev,
                                              const float *widen_allowed_dev,
                                              const float *growth_allowed_dev,
                                              const unsigned char *stale_dev,
                                              const float *widen_allowed_host,
                                              const float *growth_allowed_host,
                                              const unsigned char *stale_host,
                                              int n_leaves,
                                              unsigned int type_mask,
                                              double j_reach_scale,
                                              double now_drift,
                                              int *out_fb_count,
                                              const int *leaf_node_off_host,
                                              SourceReachRemoteLeafPrep *remote_pin_host)
{
    if(out_fb_count) {*out_fb_count = 0;}
    const bool compute_fb = (out_fb_flag != nullptr);
    if(!out_remote || !leaf_node_off_dev || n_leaves <= 0 || NTopnodes <= 0 || NTopnodes > Numnodestree) {return 1;}
    if(compute_fb && (!widen_allowed_dev || !growth_allowed_dev || !stale_dev || !out_fb_count)) {return 1;}
    const bool retired = gpu_gravity_tree_host_aos_stale();
    const bool device_aos = gpu_tree_node_arrays_on_device();
    const int top_count = NTopnodes;
    const int base = All.TreeNodeIndexBase;
    const integertime now = All.Ti_Current;
    const double max_kr = (double)All.MaxKernelRadius;
    constexpr uint64_t kInvalidBit = (1ULL << 32);
    if(!retired && !device_aos) {
        const auto *hv = mode_b_host_tree_view_if_ready();
        const bool host_view = hv && hv->tree_base == base && hv->num_nodes >= top_count;
        const auto *nodes = Nodes_base;
        const auto *ext = Extnodes_base;
        if(!host_view && (!nodes || !ext)) {return 1;}
        const auto tables = drift_kick_table_view_host();
        const int use_omp = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n_leaves);
        auto load_host_leaf = [&](int k, double &cx, double &cy, double &cz,
                                  double &len_now, double &vmax, double &divvmax,
                                  integertime &node_ti, double hmax_pt[6]) {
            if(host_view) {
                const auto &n = hv->nodes[k];
                cx = n.center[0]; cy = n.center[1]; cz = n.center[2];
                len_now = n.len; vmax = n.vmax; divvmax = n.divVmax; node_ti = (integertime)n.ti_current;
                for(int t = 0; t < 6; ++t) {hmax_pt[t] = n.hmax_per_type[t];}
            } else {
                const auto &n = nodes[k]; const auto &e = ext[k];
                cx = (double)n.center[0]; cy = (double)n.center[1]; cz = (double)n.center[2];
                len_now = (double)n.len; vmax = (double)e.vmax; divvmax = (double)e.divVmax; node_ti = n.Ti_current;
                for(int t = 0; t < 6; ++t) {hmax_pt[t] = (double)e.hmax_per_type[t];}
            }
        };
        if(!compute_fb) {
            if(!leaf_node_off_host) {return 1;}
            uint64_t stat = 0ULL;
            std::unique_ptr<SourceReachRemoteLeafPrep[]> owned_packed;
            SourceReachRemoteLeafPrep *packed = remote_pin_host;
            if(!packed) {
                try {
                    owned_packed.reset(new SourceReachRemoteLeafPrep[(size_t)n_leaves]);
                } catch(...) {
                    return 1;
                }
                packed = owned_packed.get();
            }
            bool upload_submitted = false;
            try {
#ifdef _OPENMP
#pragma omp parallel for reduction(+:stat) schedule(static) if(use_omp)
#endif
                for(int leaf = 0; leaf < n_leaves; ++leaf) {
                    SourceReachRemoteLeafPrep rp{};
                    const int k = leaf_node_off_host[leaf];
                    if(k < 0 || k >= top_count) {
                        packed[leaf] = rp;
                        stat += kInvalidBit;
                        continue;
                    }
                    double cx = 0.0, cy = 0.0, cz = 0.0, len_now = 0.0, vmax = 0.0, divvmax = 0.0, hmax_pt[6];
                    integertime node_ti = 0;
                    load_host_leaf(k, cx, cy, cz, len_now, vmax, divvmax, node_ti, hmax_pt);
                    if(!gx_sender_eval_remote_leaf_bound(cx, cy, cz, len_now, vmax, divvmax, node_ti, hmax_pt,
                                                         now, tables, type_mask, j_reach_scale, max_kr, rp)) {
                        packed[leaf] = rp; stat += kInvalidBit; continue;
                    }
                    rp.widen = 0.0;
                    rp.growth = 0.0;
                    rp.fallback = 0u;
                    packed[leaf] = rp;
                }
                if((stat >> 32) != 0ULL) {return 1;}
                using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                const Kokkos::DefaultExecutionSpace exec;
                upload_submitted = true;
                if(remote_pin_host) {
                    Kokkos::deep_copy(exec,
                        Kokkos::View<SourceReachRemoteLeafPrep *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged>(out_remote, (size_t)n_leaves),
                        Kokkos::View<const SourceReachRemoteLeafPrep *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unmanaged>(remote_pin_host, (size_t)n_leaves));
                } else {
                    Kokkos::deep_copy(exec,
                        Kokkos::View<SourceReachRemoteLeafPrep *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged>(out_remote, (size_t)n_leaves),
                        Kokkos::View<const SourceReachRemoteLeafPrep *, Kokkos::HostSpace, Unmanaged>(packed, (size_t)n_leaves));
                    /* Fence before owned_packed leaves scope. */
                    exec.fence("gx_sender_remote_leaves_host_upload");
                }
                return 0;
            } catch(...) {
                if(upload_submitted) {
                    try {Kokkos::fence("gx_sender_remote_leaves_host_err");}
                    catch(...) {
                        gizmo_fatal_hard_exit_reviewed(90009003,
                            "gpu_build_sender_remote_leaves: recovery fence failed while host upload buffer may still be in use",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                }
                return 1;
            }
        }
        if(!widen_allowed_host || !growth_allowed_host || !stale_host) {return 1;}
        uint64_t stat = 0ULL;
        /* Keep host staging buffers alive across the upload catch/fence so an
         * exception during deep_copy never destroys an in-flight DMA source. */
        std::unique_ptr<SourceReachRemoteLeafPrep[]> packed;
        std::unique_ptr<unsigned char[]> packed_fb;
        try {
            packed.reset(new SourceReachRemoteLeafPrep[(size_t)n_leaves]);
            packed_fb.reset(new unsigned char[(size_t)n_leaves]);
        } catch(...) {
            return 1;
        }
        bool upload_submitted = false;
        try {
#ifdef _OPENMP
#pragma omp parallel for reduction(+:stat) schedule(static) if(use_omp)
#endif
            for(int leaf = 0; leaf < n_leaves; ++leaf) {
                SourceReachRemoteLeafPrep rp{};
                if(DomainTask[leaf] == ThisTask) {
                    packed[leaf] = rp;
                    packed_fb[leaf] = 0;
                    continue;
                }
                const int k = DomainNodeIndex[leaf] - base;
                if(k < 0 || k >= top_count) {
                    packed[leaf] = rp;
                    packed_fb[leaf] = 0;
                    stat += kInvalidBit;
                    continue;
                }
                double cx = 0.0, cy = 0.0, cz = 0.0, len_now = 0.0, vmax = 0.0, divvmax = 0.0, hmax_pt[6];
                integertime node_ti = 0;
                load_host_leaf(k, cx, cy, cz, len_now, vmax, divvmax, node_ti, hmax_pt);
                if(!gx_sender_eval_remote_leaf_bound(cx, cy, cz, len_now, vmax, divvmax, node_ti, hmax_pt,
                                                     now, tables, type_mask, j_reach_scale, max_kr, rp)) {
                    packed[leaf] = rp; packed_fb[leaf] = 0; stat += kInvalidBit; continue;
                }
                rp.widen = TREE_NODE_WIDENING_DELTA(vmax, now_drift);
                rp.growth = divvmax * now_drift;
                const bool fb = stale_host[leaf] || !(rp.widen <= (double)widen_allowed_host[leaf])
                    || !(rp.growth <= (double)growth_allowed_host[leaf]);
                rp.fallback = fb ? 1u : 0u;
                packed[leaf] = rp;
                const unsigned char want_fb = (fb && rp.node_h > 0.0) ? 1u : 0u;
                packed_fb[leaf] = want_fb;
                stat += (uint64_t)want_fb;
            }
            if((stat >> 32) != 0ULL) {return 1;}
            const int fb_count = (int)(stat & 0xffffffffULL);
            using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
            const Kokkos::DefaultExecutionSpace exec;
            upload_submitted = true;
            Kokkos::deep_copy(exec,
                Kokkos::View<SourceReachRemoteLeafPrep *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged>(out_remote, (size_t)n_leaves),
                Kokkos::View<const SourceReachRemoteLeafPrep *, Kokkos::HostSpace, Unmanaged>(packed.get(), (size_t)n_leaves));
            if(fb_count > 0) {
                Kokkos::deep_copy(exec,
                    Kokkos::View<unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged>(out_fb_flag, (size_t)n_leaves),
                    Kokkos::View<const unsigned char *, Kokkos::HostSpace, Unmanaged>(packed_fb.get(), (size_t)n_leaves));
            }
            /* Fence before packed/packed_fb leave scope. */
            exec.fence("gx_sender_remote_leaves_host_upload");
            upload_submitted = false;
            *out_fb_count = fb_count;
            return 0;
        } catch(...) {
            if(upload_submitted) {
                try {Kokkos::fence("gx_sender_remote_leaves_host_err");}
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "gpu_build_sender_remote_leaves: recovery fence failed while host upload buffers may still be in use",
                        __FILE__, __LINE__, __FUNCTION__);
                }
            }
            return 1;
        }
    }
    const auto *m = gpu_gravity_tree_soa();
    if(retired && (!gpu_gravity_tree_valid() || !m || top_count > gpu_gravity_tree_capacity() ||
                   top_count > m->hmax_per_type_cap || !m->center || !m->len || !m->vmax ||
                   !m->divVmax || !m->node_ti || !m->hmax_per_type)) {return 1;}
    const auto *nodes = Nodes_base;
    const auto *ext = Extnodes_base;
    if(!retired && (!nodes || !ext)) {return 1;}
    DriftKickTableView tables{};
    if(drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &tables, /*stop_on_oom=*/false) != 0) {return 1;}
    const auto soa = retired ? *m : gpu_gravity_tree_soa_t{};
    uint64_t stat = 0ULL;
    try {
        Kokkos::parallel_reduce("gx_sender_remote_leaves", n_leaves,
            KOKKOS_LAMBDA(int leaf, uint64_t &acc) {
                SourceReachRemoteLeafPrep rp{};
                const int k = leaf_node_off_dev[leaf];
                if(k < 0) {
                    out_remote[leaf] = rp;
                    if(compute_fb) {out_fb_flag[leaf] = 0;}
                    return;
                }
                if(k >= top_count) {
                    out_remote[leaf] = rp;
                    if(compute_fb) {out_fb_flag[leaf] = 0;}
                    acc += kInvalidBit;
                    return;
                }
                double cx = 0.0, cy = 0.0, cz = 0.0, len_now = 0.0, vmax = 0.0, divvmax = 0.0, hmax_pt[6];
                integertime node_ti = 0;
                if(retired) {
                    cx = (double)soa.center[k][0];
                    cy = (double)soa.center[k][1];
                    cz = (double)soa.center[k][2];
                    len_now = (double)soa.len[k];
                    vmax = (double)soa.vmax[k];
                    divvmax = (double)soa.divVmax[k];
                    node_ti = soa.node_ti[k];
                    for(int t = 0; t < 6; ++t) {hmax_pt[t] = (double)soa.hmax_per_type[(size_t)k * 6u + (size_t)t];}
                } else {
                    const auto &n = nodes[k];
                    const auto &e = ext[k];
                    cx = (double)n.center[0];
                    cy = (double)n.center[1];
                    cz = (double)n.center[2];
                    len_now = (double)n.len;
                    vmax = (double)e.vmax;
                    divvmax = (double)e.divVmax;
                    node_ti = n.Ti_current;
                    for(int t = 0; t < 6; ++t) {hmax_pt[t] = (double)e.hmax_per_type[t];}
                }
                if(!gx_sender_eval_remote_leaf_bound(cx, cy, cz, len_now, vmax, divvmax, node_ti, hmax_pt,
                                                     now, tables, type_mask, j_reach_scale, max_kr, rp)) {
                    out_remote[leaf] = rp;
                    if(compute_fb) {out_fb_flag[leaf] = 0;}
                    acc += kInvalidBit;
                    return;
                }
                if(compute_fb) {
                    rp.widen = TREE_NODE_WIDENING_DELTA(vmax, now_drift);
                    rp.growth = divvmax * now_drift;
                    const bool fb = stale_dev[leaf] || !(rp.widen <= (double)widen_allowed_dev[leaf])
                        || !(rp.growth <= (double)growth_allowed_dev[leaf]);
                    rp.fallback = fb ? 1u : 0u;
                    out_remote[leaf] = rp;
                    const unsigned char want_fb = (fb && rp.node_h > 0.0) ? 1u : 0u;
                    out_fb_flag[leaf] = want_fb;
                    acc += (uint64_t)want_fb;
                } else {
                    rp.widen = 0.0;
                    rp.growth = 0.0;
                    rp.fallback = 0u;
                    out_remote[leaf] = rp;
                }
            }, Kokkos::Sum<uint64_t>(stat));
    } catch(...) {
        try {Kokkos::fence("gx_sender_remote_leaves_err");} catch(...) {}
        return 1;
    }
    const int error = gizmo_gpu_check_last_error("gx_sender_remote_leaves", n_leaves, -1, false);
    if(error || (stat >> 32) != 0ULL) {return 1;}
    if(out_fb_count) {*out_fb_count = (int)(stat & 0xffffffffULL);}
    return 0;
}

/* --- dispatcher ---------------------------------------------------------- */

/* ============================================================================
 * THE TWO SHARED PER-NODE UNITS.  The full sweep below and the SUBSET consumer both run
 * exactly these, so a field added to one is added to both by construction; a hand-copied
 * field list in a second consumer is how a subset path silently goes stale.
 * ========================================================================== */

/* Every device-visible mirror field whose canonical AoS value can change BETWEEN TREE
 * BUILDS: drift moves the positions and lengths, a kick raises the velocities and vmax.
 * Everything else the walk reads (mass, maxsoft, the topology, the payload moments) is
 * build- or moment-refresh-owned, and is deliberately absent. */
struct gpu_node_mirror_ptrs_t {
    MyFloat           *len;
    integertime       *node_ti;
    Vec3<MyGravFloat> *s;
    Vec3<MyGravFloat> *vs;
    MyGravFloat       *hmax;
    MyGravFloat       *vmax;
    unsigned int      *bitflags;
    MyFloat           *hmax_per_type;
    int                hmax_per_type_cap;
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Vec3<MyGravFloat> *rt_s;
    Vec3<MyGravFloat> *rt_vs;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    Vec3<MyGravFloat> *s_dm;
    Vec3<MyGravFloat> *vs_dm;
#endif
#ifdef SINK_NODE_MOTION_TRACKED
    Vec3<MyGravFloat> *sink_pos;
    Vec3<MyGravFloat> *sink_vel;
#endif
};

static inline struct gpu_node_mirror_ptrs_t gpu_node_mirror_ptrs(struct gpu_gravity_tree_soa_t *soa)
{
    struct gpu_node_mirror_ptrs_t m;
    m.len = soa->len; m.node_ti = soa->node_ti; m.s = soa->s; m.vs = soa->node_vs;
    m.hmax = soa->hmax; m.vmax = soa->vmax; m.bitflags = soa->bitflags;
    m.hmax_per_type = soa->hmax_per_type; m.hmax_per_type_cap = soa->hmax_per_type_cap;
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    m.rt_s = soa->rt_source_lum_s; m.rt_vs = soa->rt_source_lum_vs;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    m.s_dm = soa->s_dm; m.vs_dm = soa->vs_dm;
#endif
#ifdef SINK_NODE_MOTION_TRACKED
    m.sink_pos = soa->sink_pos; m.sink_vel = soa->sink_vel;
#endif
    return m;
}

/* Advance ONE node's canonical AoS state to `ti_target`.
 * `fold_kick` is the caller's: every venue folds a pending kick only when it moves the node
 * forward -- the host (force_drift_node) returns early on a node already at the target time, and
 * the sweep's refresh pass, which falls through at dt = 0 to rewrite the mirror, passes 0 there. */
static KOKKOS_INLINE_FUNCTION int
gpu_node_drift_apply(struct NODE *Nodes_uvm, struct extNODE *Extnodes_uvm, int no,
                     integertime ti_target, double dt_drift, double dt_widen,
                     int fold_kick, double max_kernel_radius)
{
    /* The arithmetic is the shared node-motion unit (gravtree_moment_kernel.h), the same one the host
       lazy drift runs; the kick is folded only when the caller asks (see above). */
    const int fold = fold_kick && (Nodes_uvm[no].u.d.bitflags & (1u << BITFLAG_NODEHASBEENKICKED));
    const node_motion_in_arrays node = {Nodes_uvm, Extnodes_uvm, no};
    if(fold) {
        node_motion_fold_kick(node);
        Nodes_uvm[no].u.d.bitflags &= (~(1u << BITFLAG_NODEHASBEENKICKED));
    }
    node_motion_advance(node, dt_drift, dt_widen);
    const int invalid = node_hmax_drift(Extnodes_uvm[no], dt_widen, max_kernel_radius);

    Nodes_uvm[no].Ti_current = ti_target;
    return invalid;   /* nonzero: the node's kernel-length bounds were set to the ceiling, and must be reported */
}

static KOKKOS_INLINE_FUNCTION int gpu_foreign_node_drift_in_mirror(const struct gpu_gravity_tree_soa_t &m, long k,
                                                                    integertime ti_target, const struct DriftKickTableView *view,
                                                                    int refresh_all, double max_kernel_radius)
{
    const int current = (m.node_ti[k] == ti_target);
    if(current && !refresh_all) {return 0;}
    double dt_drift = 0, dt_widen = 0;
    if(!current) {
        const double dilation = node_timestep_dilation_factor_at(Vec3<double>{(double)m.s[k][0], (double)m.s[k][1], (double)m.s[k][2]});
        node_motion_intervals(m.node_ti[k], ti_target, dilation, view, dt_drift, dt_widen);
    }
    node_motion_prediction n = {};
    for(int j = 0; j < 3; j++) {n.s_[j] = (MyFloat)m.s[k][j]; n.vs_[j] = (MyFloat)m.node_vs[k][j]; n.dp_[j] = 0;}
    n.len_ = m.len[k]; n.mass_ = (double)m.mass[k]; n.vmax_ = (double)m.vmax[k];
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    for(int j = 0; j < 3; j++) {n.rt_s_[j] = (MyFloat)m.rt_source_lum_s[k][j]; n.rt_vs_[j] = (MyFloat)m.rt_source_lum_vs[k][j]; n.rt_dp_[j] = 0;}
    n.lum_tot_ = 0; for(int b = 0; b < N_RT_FREQ_BINS; b++) {n.lum_tot_ += (double)m.stellar_lum[k * N_RT_FREQ_BINS + b];}
#endif
#ifdef DM_SCALARFIELD_SCREENING
    if(m.s_dm && m.vs_dm && m.mass_dm) {
        for(int j = 0; j < 3; j++) {n.s_dm_[j] = (MyFloat)m.s_dm[k][j]; n.vs_dm_[j] = (MyFloat)m.vs_dm[k][j]; n.dp_dm_[j] = 0;}
        n.mass_dm_ = (double)m.mass_dm[k];
    }
#endif
#ifdef SINK_NODE_MOTION_TRACKED
    if(m.sink_pos && m.sink_vel && m.sink_mass) {
        for(int j = 0; j < 3; j++) {n.sink_pos_[j] = (MyFloat)m.sink_pos[k][j]; n.sink_vel_[j] = (MyFloat)m.sink_vel[k][j]; n.sink_dp_[j] = 0;}
        n.sink_mass_ = (double)m.sink_mass[k];
    }
#endif
    unsigned int flags = m.bitflags[k];
    if(!current && (flags & (1u << BITFLAG_NODEHASBEENKICKED))) {node_motion_fold_kick(n); flags &= ~(1u << BITFLAG_NODEHASBEENKICKED);}
    node_motion_advance(n, dt_drift, dt_widen);
    struct extNODE e; memset(&e, 0, sizeof(e)); e.hmax = (MyFloat)m.hmax[k]; e.divVmax = (MyFloat)m.divVmax[k];
    const int bad = node_hmax_drift(e, dt_widen, max_kernel_radius);
    m.s[k] = {(MyGravFloat)n.s_[0], (MyGravFloat)n.s_[1], (MyGravFloat)n.s_[2]};
    m.node_vs[k] = {(MyGravFloat)n.vs_[0], (MyGravFloat)n.vs_[1], (MyGravFloat)n.vs_[2]};
    m.len[k] = n.len_; m.node_ti[k] = ti_target; m.hmax[k] = (MyGravFloat)((e.hmax < 1.e30) ? (double)e.hmax : 1.e30); m.bitflags[k] = flags;
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    m.rt_source_lum_s[k] = {(MyGravFloat)n.rt_s_[0], (MyGravFloat)n.rt_s_[1], (MyGravFloat)n.rt_s_[2]};
    m.rt_source_lum_vs[k] = {(MyGravFloat)n.rt_vs_[0], (MyGravFloat)n.rt_vs_[1], (MyGravFloat)n.rt_vs_[2]};
#endif
#ifdef DM_SCALARFIELD_SCREENING
    if(m.s_dm && m.vs_dm) {
        m.s_dm[k] = {(MyGravFloat)n.s_dm_[0], (MyGravFloat)n.s_dm_[1], (MyGravFloat)n.s_dm_[2]};
        m.vs_dm[k] = {(MyGravFloat)n.vs_dm_[0], (MyGravFloat)n.vs_dm_[1], (MyGravFloat)n.vs_dm_[2]};
    }
#endif
#ifdef SINK_NODE_MOTION_TRACKED
    if(m.sink_pos && m.sink_vel) {
        m.sink_pos[k] = {(MyGravFloat)n.sink_pos_[0], (MyGravFloat)n.sink_pos_[1], (MyGravFloat)n.sink_pos_[2]};
        m.sink_vel[k] = {(MyGravFloat)n.sink_vel_[0], (MyGravFloat)n.sink_vel_[1], (MyGravFloat)n.sink_vel_[2]};
    }
#endif
    return bad;
}

/* ============================================================================
 * THE CANONICAL-MIRROR UNIT (host AoS retired: gpu_gravity_tree_host_aos_stale).  The local tree's
 * canonical state then lives in the mirror at the AoS precision (the retirement requires
 * MyGravFloat == MyFloat, and the pending kicks are the mirror's dp / ti_lastkicked arrays), so a
 * node is advanced IN the mirror by the same shared node-motion arithmetic and the same kernel-length
 * growth the AoS unit above runs, and there is nothing left to publish.  Local nodes only: a foreign
 * node keeps the foreign range's own lease.
 * ========================================================================== */
struct node_motion_in_mirror {
    const struct gpu_gravity_tree_soa_t *m; int k;
    KOKKOS_INLINE_FUNCTION MyGravFloat &s(int j)  const {return m->s[k][j];}
    KOKKOS_INLINE_FUNCTION MyGravFloat &vs(int j) const {return m->node_vs[k][j];}
    KOKKOS_INLINE_FUNCTION MyDouble    &dp(int j) const {return m->dp[k][j];}
    KOKKOS_INLINE_FUNCTION MyFloat     &len()     const {return m->len[k];}
    KOKKOS_INLINE_FUNCTION double       mass()    const {return (double) m->mass[k];}
    KOKKOS_INLINE_FUNCTION double       vmax()    const {return (double) m->vmax[k];}
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    KOKKOS_INLINE_FUNCTION MyGravFloat &rt_s(int j)  const {return m->rt_source_lum_s[k][j];}
    KOKKOS_INLINE_FUNCTION MyGravFloat &rt_vs(int j) const {return m->rt_source_lum_vs[k][j];}
    KOKKOS_INLINE_FUNCTION MyDouble    &rt_dp(int j) const {return m->rt_dp[k][j];}
    KOKKOS_INLINE_FUNCTION double       lum_tot()    const {double l = 0; for(int b = 0; b < N_RT_FREQ_BINS; b++) {l += (double) m->stellar_lum[(long) k * N_RT_FREQ_BINS + b];} return l;}
#endif
#ifdef DM_SCALARFIELD_SCREENING
    KOKKOS_INLINE_FUNCTION MyGravFloat &s_dm(int j)  const {return m->s_dm[k][j];}
    KOKKOS_INLINE_FUNCTION MyGravFloat &vs_dm(int j) const {return m->vs_dm[k][j];}
    KOKKOS_INLINE_FUNCTION MyDouble    &dp_dm(int j) const {return m->dp_dm[k][j];}
    KOKKOS_INLINE_FUNCTION double       mass_dm()    const {return (double) m->mass_dm[k];}
#endif
#ifdef SINK_NODE_MOTION_TRACKED
    KOKKOS_INLINE_FUNCTION MyGravFloat &sink_pos(int j) const {return m->sink_pos[k][j];}
    KOKKOS_INLINE_FUNCTION MyGravFloat &sink_vel(int j) const {return m->sink_vel[k][j];}
    KOKKOS_INLINE_FUNCTION MyDouble    &sink_dp(int j)  const {return m->sink_dp[k][j];}
    KOKKOS_INLINE_FUNCTION double       sink_mass()     const {return (double) m->sink_mass[k];}
#endif
};

/* return_node_timestep_dilation_factor_P, reading the node centre from the mirror. */
static KOKKOS_INLINE_FUNCTION double mirror_node_dilation(const struct gpu_gravity_tree_soa_t &m, int k)
{
#if defined(USE_TIMESTEP_DILATION_FOR_ZOOMS) && !defined(DILATION_FOR_STELLAR_KINEMATICS_ONLY)
    Vec3<double> pos = {};
#if defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    pos = Vec3<double>{(double) m.s[k][0], (double) m.s[k][1], (double) m.s[k][2]};
#else
    (void) m; (void) k;
#endif
    return node_timestep_dilation_factor_at(pos);
#else
    (void) m; (void) k; return 1.0;
#endif
}

/* kick_node_time_valid on the mirror's canonical state. */
static KOKKOS_INLINE_FUNCTION bool mirror_kick_time_valid(const struct gpu_gravity_tree_soa_t &m, int k, integertime target)
{
    return m.node_ti[k] <= target &&
           (!(m.bitflags[k] & (1u << BITFLAG_NODEHASBEENKICKED)) || m.ti_lastkicked[k] == m.node_ti[k]);
}

/* gpu_node_drift_apply on the mirror: fold (when asked and kicked), advance, grow the kernel-length
 * bounds through the shared node_hmax_drift, stamp the time.  Nonzero: bounds set to the ceiling. */
static KOKKOS_INLINE_FUNCTION int
mirror_node_drift_apply(const struct gpu_gravity_tree_soa_t &m, int k, integertime ti_target,
                        double dt_drift, double dt_widen, int fold_kick, double max_kernel_radius)
{
    const unsigned int kicked = (1u << BITFLAG_NODEHASBEENKICKED);
    const node_motion_in_mirror node = {&m, k};
    if(fold_kick && (m.bitflags[k] & kicked)) {
        node_motion_fold_kick(node);
        m.bitflags[k] &= ~kicked;
    }
    node_motion_advance(node, dt_drift, dt_widen);
    struct extNODE e;
    memset(&e, 0, sizeof(e));
    e.hmax = (MyFloat) m.hmax[k]; e.divVmax = (MyFloat) m.divVmax[k];
    const bool bands = m.hmax_per_type && k < m.hmax_per_type_cap;
    for(int t = 0; t < 6; t++) {e.hmax_per_type[t] = bands ? m.hmax_per_type[(size_t) k * 6ULL + (size_t) t] : (MyFloat) 0;}
    const int invalid = node_hmax_drift(e, dt_widen, max_kernel_radius);
    m.hmax[k] = (MyGravFloat) e.hmax;
    if(bands) {for(int t = 0; t < 6; t++) {m.hmax_per_type[(size_t) k * 6ULL + (size_t) t] = e.hmax_per_type[t];}}
    m.node_ti[k] = ti_target;
    return invalid;
}

/* Bring one local mirror slot to ti_target (a node already there keeps its pending kick).  When
 * `preflight`, a node whose time or kick stamp is inconsistent is reported instead of drifted.  When
 * `refresh_current` (the full-refresh sweep), a node already there takes the AoS unit's zero-time
 * apply: no motion and no fold, but its kernel-length bounds are validated exactly as the sweep does. */
static KOKKOS_INLINE_FUNCTION int
mirror_node_bring_current(const struct gpu_gravity_tree_soa_t &m, int k, integertime ti_target,
                          const struct DriftKickTableView &table_view, double max_kernel_radius, bool preflight,
                          bool refresh_current = false)
{
    if(preflight && !mirror_kick_time_valid(m, k, ti_target)) {return 1;}
    if(m.node_ti[k] == ti_target) {
        return refresh_current ? mirror_node_drift_apply(m, k, ti_target, 0.0, 0.0, /*fold_kick=*/0, max_kernel_radius) : 0;
    }
    double dt_drift, dt_widen;
    node_motion_intervals(m.node_ti[k], ti_target, mirror_node_dilation(m, k), &table_view, dt_drift, dt_widen);
    return mirror_node_drift_apply(m, k, ti_target, dt_drift, dt_widen, /*fold_kick=*/1, max_kernel_radius);
}

/* The local mirror is canonical and complete enough to drift in place (soa is the mirror in hand). */
static int mirror_is_canonical(const struct gpu_gravity_tree_soa_t *soa)
{
    return soa && soa == gpu_gravity_tree_soa() && gpu_gravity_tree_mirror_canonical();
}

/* Destination-precision values shared by direct and staged mirror publication. */
struct GpuDirtyMirrorRecord {
    int slot;
    MyFloat len;
    integertime node_ti;
    Vec3<MyGravFloat> s, vs;
    MyGravFloat hmax, vmax;
    unsigned int bitflags;
    MyFloat hmax_per_type[6];
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Vec3<MyGravFloat> rt_s, rt_vs;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    Vec3<MyGravFloat> s_dm, vs_dm;
#endif
#ifdef SINK_NODE_MOTION_TRACKED
    Vec3<MyGravFloat> sink_pos, sink_vel;
#endif
};
static_assert(std::is_trivial<GpuDirtyMirrorRecord>::value &&
              std::is_standard_layout<GpuDirtyMirrorRecord>::value,
              "Dirty mirror records must be POD for byte copies");

static KOKKOS_INLINE_FUNCTION bool
gpu_node_mirror_has_type_bounds(const gpu_node_mirror_ptrs_t &m, int k)
{
    return m.hmax_per_type && k >= 0 && k < m.hmax_per_type_cap;
}

static KOKKOS_INLINE_FUNCTION void
gpu_node_mirror_pack(GpuDirtyMirrorRecord &r, const gpu_node_mirror_ptrs_t &m, int k,
                     const struct NODE &node, const struct extNODE &ext)
{
    r.slot = k;
    r.len = node.len;
    r.node_ti = m.node_ti ? node.Ti_current : 0;
    r.s = {(MyGravFloat)node.u.d.s[0], (MyGravFloat)node.u.d.s[1], (MyGravFloat)node.u.d.s[2]};
    r.vs = {(MyGravFloat)ext.vs[0], (MyGravFloat)ext.vs[1], (MyGravFloat)ext.vs[2]};
    /* Keep a domain-covering reach finite in a single-precision mirror. */
    r.hmax = (MyGravFloat)((ext.hmax < 1.0e30) ? (double)ext.hmax : 1.0e30);
    r.bitflags = node.u.d.bitflags;
    const bool type_bounds = gpu_node_mirror_has_type_bounds(m, k);
    for(int t = 0; t < 6; t++) {r.hmax_per_type[t] = type_bounds ? ext.hmax_per_type[t] : 0;}
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    r.rt_s = {(MyGravFloat)node.rt_source_lum_s[0], (MyGravFloat)node.rt_source_lum_s[1], (MyGravFloat)node.rt_source_lum_s[2]};
    r.rt_vs = {(MyGravFloat)ext.rt_source_lum_vs[0], (MyGravFloat)ext.rt_source_lum_vs[1], (MyGravFloat)ext.rt_source_lum_vs[2]};
#endif
#ifdef DM_SCALARFIELD_SCREENING
    r.s_dm = {(MyGravFloat)node.s_dm[0], (MyGravFloat)node.s_dm[1], (MyGravFloat)node.s_dm[2]};
    r.vs_dm = {(MyGravFloat)ext.vs_dm[0], (MyGravFloat)ext.vs_dm[1], (MyGravFloat)ext.vs_dm[2]};
#endif
#ifdef SINK_NODE_MOTION_TRACKED
    r.sink_pos = {(MyGravFloat)node.sink_pos[0], (MyGravFloat)node.sink_pos[1], (MyGravFloat)node.sink_pos[2]};
    r.sink_vel = {(MyGravFloat)node.sink_vel[0], (MyGravFloat)node.sink_vel[1], (MyGravFloat)node.sink_vel[2]};
#endif
    r.vmax = m.vmax ? (MyGravFloat)ext.vmax : 0;
}

/* The moment refresh copies several of these fields back into the AoS, so each store
 * overwrites the slot with its canonical value. */
static KOKKOS_INLINE_FUNCTION void
gpu_node_mirror_scatter(const gpu_node_mirror_ptrs_t &m, const GpuDirtyMirrorRecord &r)
{
    const int k = r.slot;
    m.len[k] = r.len;
    if(m.node_ti) {m.node_ti[k] = r.node_ti;}  /* widen-on-open reads the length and its time */
    m.s[k] = r.s;
    m.vs[k] = r.vs;
    m.hmax[k] = r.hmax;
    m.bitflags[k] = r.bitflags;
    if(gpu_node_mirror_has_type_bounds(m, k)) {
        for(int t = 0; t < 6; t++) {m.hmax_per_type[(size_t)k * 6ULL + (size_t)t] = r.hmax_per_type[t];}
    }
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    m.rt_s[k] = r.rt_s;
    m.rt_vs[k] = r.rt_vs;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    m.s_dm[k] = r.s_dm;
    m.vs_dm[k] = r.vs_dm;
#endif
#ifdef SINK_NODE_MOTION_TRACKED
    m.sink_pos[k] = r.sink_pos;
    m.sink_vel[k] = r.sink_vel;
#endif
    if(m.vmax) {m.vmax[k] = r.vmax;}
}

static KOKKOS_INLINE_FUNCTION void
gpu_node_mirror_publish(const gpu_node_mirror_ptrs_t &m, int k, int no,
                        struct NODE *Nodes_uvm, struct extNODE *Extnodes_uvm)
{
    GpuDirtyMirrorRecord r;
    gpu_node_mirror_pack(r, m, k, Nodes_uvm[no], Extnodes_uvm[no]);
    gpu_node_mirror_scatter(m, r);
}

static KOKKOS_INLINE_FUNCTION bool kick_node_time_valid(const NODE &node, const extNODE &ext,
                                                       integertime target)
{
    return node.Ti_current <= target &&
           (!(node.u.d.bitflags & (1u << BITFLAG_NODEHASBEENKICKED)) || ext.Ti_lastkicked == node.Ti_current);
}

extern "C" int gpu_force_drift_nodes_ex(integertime time1, int refresh_mirrors_already_current, bool *canonical_apply_started)
{
    const bool kick_preflight = canonical_apply_started != nullptr;
    GIZMO_GPU_ENSURE_ALL_FRESH();

    if(Numnodestree <= 0) {return 0;}

    /* This sweep skips any node already at time1 and therefore also skips writing that
     * node's SoA mirror. A host lazy drift advances Nodes[].Ti_current without touching
     * the mirror, so if the host has already drifted to time1 the sweep would leave the
     * walk reading pre-drift geometry. The routing keeps the two apart -- a step whose
     * tree update runs on the host also walks on the host -- and this is the check that
     * the two never disagree. The caller treats a nonzero return as a controlled stop
     * taken by every rank at the next poll, so no rank exits a collective alone. */
    if(force_host_lazy_drift_ti() == time1 && !refresh_mirrors_already_current) {
        printf("gpu_force_drift_nodes: task %d already drifted nodes on the host at this time; the device node mirror cannot be brought up to date by a sweep that skips them\n", ThisTask);
        return 1;
    }

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->len || !soa->node_ti || !soa->s || !soa->node_vs || !soa->bitflags
            || !soa->hmax || !soa->vmax) {
        printf("gpu_force_drift_nodes: SoA mirrors not ready\n");
        return 1;
    }

    /* Refresh the table mirror unconditionally (cheap; 16 KB) and take the log-time
     * bounds from current All.*, so a restart that moved TimeMax cannot leave the
     * mirror describing the old span. */
    struct DriftKickTableView table_view;
    if(drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &table_view, !kick_preflight) != 0) {return 1;}   /* soft bad-stop propagated: no kernel launch without the tables */

    int      tree_base        = All.TreeNodeIndexBase;
    int      n_local_nodes  = Numnodestree;
    int      n_foreign_nodes = Numforeignnodes;
    int      maxNodes_snap  = MaxNodes;               /* foreign-range base */
    int      n_nodes        = n_local_nodes + n_foreign_nodes;

    integertime ti_target   = time1;
    const int   refresh_all = refresh_mirrors_already_current;   /* captured by value */

    /* Use the SHIFTED pointers (Nodes = Nodes_base - tree_base, Extnodes = Extnodes_base - tree_base)
     * so that Nodes_uvm[tree_base + k] == Nodes_base[k] for all k in [0, Numnodestree). */
    struct NODE     *Nodes_uvm    = Nodes;
    struct extNODE  *Extnodes_uvm = Extnodes;

    /* The mirror pointers, packed: the kernel captures ONE value, and the subset consumer
     * fills the same pack from the same SoA so both publish through one unit. */
    const struct gpu_node_mirror_ptrs_t mirror = gpu_node_mirror_ptrs(soa);
    const double max_kernel_radius = (double) All.MaxKernelRadius;

    const int foreign_in_mirror_only = (n_foreign_nodes > 0 && let_foreign_aos_is_lazy());
    if(kick_preflight && (!Nodes_uvm || !Extnodes_uvm ||
        n_local_nodes > gpu_gravity_tree_capacity() ||
        (n_foreign_nodes > 0 && maxNodes_snap + n_foreign_nodes > gpu_gravity_tree_capacity()))) {return 1;}
    if(foreign_in_mirror_only) {
        if(kick_preflight) {*canonical_apply_started = true;}
        int bad = 0;
        const struct gpu_gravity_tree_soa_t m = *soa;
        const long max_nodes_l = (long)MaxNodes;
        Kokkos::parallel_reduce("gpu_force_drift_foreign_in_mirror", n_foreign_nodes, KOKKOS_LAMBDA(int slot, int &invalid) {
            const long k = max_nodes_l + slot;
            if(kick_preflight && m.node_ti[k] > ti_target) {invalid |= 1; return;}
            invalid |= gpu_foreign_node_drift_in_mirror(m, k, ti_target, &table_view, refresh_all, max_kernel_radius);
        }, Kokkos::BOr<int>(bad));
        const int foreign_error = gizmo_gpu_check_last_error("gpu_force_drift_foreign_in_mirror", n_foreign_nodes);
        node_bound_invalid_report(&bad, "gpu_force_drift_foreign_in_mirror");
        if(foreign_error || (kick_preflight && bad)) {return 2;}
    }
    /* Host AoS retired: the local tree is canonical in the mirror and is drifted there on the device;
     * the node arrays are not touched.  Foreign nodes follow their own lease below. */
    const int local_in_mirror = mirror_is_canonical(soa);
    if(local_in_mirror && n_local_nodes > 0) {
        if(kick_preflight) {*canonical_apply_started = true;}
        int bad = 0;
        const struct gpu_gravity_tree_soa_t m = *soa;
        const bool refresh_current = (refresh_all != 0);
        Kokkos::parallel_reduce("gpu_force_drift_local_in_mirror", n_local_nodes, KOKKOS_LAMBDA(int k, int &invalid) {
            invalid |= mirror_node_bring_current(m, k, ti_target, table_view, max_kernel_radius, kick_preflight, refresh_current);
        }, Kokkos::BOr<int>(bad));
        const int drift_error = gizmo_gpu_check_last_error("gpu_force_drift_local_in_mirror", n_local_nodes);
        node_bound_invalid_report(&bad, "gpu_force_drift_local_in_mirror");
        /* A failed sweep leaves the tree partly advanced: never certified, whatever the caller. */
        if(drift_error || (kick_preflight && bad)) {return 2;}
    }

#if !defined(GPU_TREE_NODE_ARRAYS_PLACEMENT) || (GPU_TREE_NODE_ARRAYS_PLACEMENT != 2)
    /* Host-resident AoS path (e.g. Frontier MI250X over 36 GB/s IF): drift Nodes[]/Extnodes[]
     * in-place on host OpenMP and stream write-only mirror stores into the SoA, avoiding bulk
     * H2D prefetch/migration of hundreds of MB of AoS pages that host walks would fault back. */
    {
        if(kick_preflight) {*canonical_apply_started = true;}
        int bound_invalid_host = 0;
        const int n_host_nodes = foreign_in_mirror_only ? n_local_nodes : n_nodes;
        const int kk_first = local_in_mirror ? n_local_nodes : 0;   /* the local range was drifted in the mirror */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:bound_invalid_host) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n_host_nodes - kk_first))
#endif
        for(int kk = kk_first; kk < n_host_nodes; kk++) {
            const int k  = (kk < n_local_nodes) ? kk : (maxNodes_snap + (kk - n_local_nodes));
            const int no = tree_base + k;
            if(kick_preflight && !kick_node_time_valid(Nodes_uvm[no], Extnodes_uvm[no], ti_target)) {
                bound_invalid_host |= 1;
                continue;
            }
            const bool node_already_current = (Nodes_uvm[no].Ti_current == ti_target);
            if(node_already_current && !refresh_all) {continue;}
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
            const double dilation = return_node_timestep_dilation_factor(no);
#else
            const double dilation = 1.0;
#endif
            double dt_drift = 0.0, dt_widen = 0.0;
            if(!node_already_current) {node_motion_intervals(Nodes_uvm[no].Ti_current, ti_target, dilation, &table_view, dt_drift, dt_widen);}
            if(gpu_node_drift_apply(Nodes_uvm, Extnodes_uvm, no, ti_target,
                                    dt_drift, dt_widen, /*fold_kick=*/!node_already_current, max_kernel_radius)) {bound_invalid_host = 1;}
            gpu_node_mirror_publish(mirror, k, no, Nodes_uvm, Extnodes_uvm);
        }
        node_bound_invalid_report(&bound_invalid_host, "gpu_force_drift_nodes");
        if(kick_preflight && bound_invalid_host) {return 2;}
        gpu_gravity_soa_mark_drift_certified(time1);
        if(refresh_mirrors_already_current) {gpu_node_dirty_begin_epoch();}
        return 0;
    }
#else
    int bound_invalid = 0;
    const int n_gpu_nodes = foreign_in_mirror_only ? n_local_nodes : n_nodes;
    const int kk_first = local_in_mirror ? n_local_nodes : 0;

    if(kk_first < n_gpu_nodes) {
        /* Prefetch only the live AoS ranges that this sweep will read and write. */
        void *ranges[4];
        size_t lengths[4];
        int nr = 0;
        if(!local_in_mirror && n_local_nodes > 0) {
            ranges[nr] = Nodes_base;    lengths[nr++] = (size_t) n_local_nodes * sizeof(struct NODE);
            ranges[nr] = Extnodes_base; lengths[nr++] = (size_t) n_local_nodes * sizeof(struct extNODE);
        }
        if(!foreign_in_mirror_only && n_foreign_nodes > 0) {
            ranges[nr] = Nodes_base + maxNodes_snap;    lengths[nr++] = (size_t) n_foreign_nodes * sizeof(struct NODE);
            ranges[nr] = Extnodes_base + maxNodes_snap; lengths[nr++] = (size_t) n_foreign_nodes * sizeof(struct extNODE);
        }
        if(nr > 0) {gizmo_gpu_prefetch_shared_to_device(nr, ranges, lengths, "gravity tree nodes");}

        if(kick_preflight) {*canonical_apply_started = true;}
        Kokkos::parallel_reduce("gpu_force_drift_nodes", Kokkos::RangePolicy<>(kk_first, n_gpu_nodes), KOKKOS_LAMBDA(int kk, int &invalid) {
            /* kk in [0, n_local_nodes) drives local nodes; kk in
             * [n_local_nodes, n_local_nodes + n_foreign_nodes) drives foreign
             * nodes installed by LET unpack (slot index in [0, Numforeignnodes)).
             * SoA index `k` differs from iteration index for foreign nodes:
             *   local:    k_soa = kk          ; no = tree_base + kk
             *   foreign:  k_soa = maxNodes_snap + (kk - n_local_nodes)
             *             no    = tree_base + maxNodes_snap + (kk - n_local_nodes) */
            int k, no;
            if(kk < n_local_nodes) {
                k  = kk;
                no = tree_base + kk;
            } else {
                int slot = kk - n_local_nodes;
                k  = maxNodes_snap + slot;
                no = tree_base + maxNodes_snap + slot;
            }
            /* Already at the target time.  Normally there is nothing to do -- but a
             * host lazy drift advances the node WITHOUT writing its mirror, so the
             * mirror can be stale while the node is current, and skipping here is
             * what leaves it that way.  When the caller asks, fall through with a
             * zero drift: s, len and hmax are all advanced by dt, so a zero dt
             * changes none of them, a pending kick stays pending (it is folded only
             * by a forward drift), and the tail rewrites the mirror from the node's
             * current values.  Cost is a full mirror rewrite; there is no other
             * effect. */
            if(kick_preflight && !kick_node_time_valid(Nodes_uvm[no], Extnodes_uvm[no], ti_target)) {invalid |= 1; return;}
            const bool node_already_current = (Nodes_uvm[no].Ti_current == ti_target);
            if(node_already_current && !refresh_all) {return;}

            const double dilation = return_node_timestep_dilation_factor_P(no, Nodes_uvm);

            /* Same value as the host get_drift_factor(.., .., no, 1): one interpolator, one view. */
            double dt_drift = 0.0, dt_widen = 0.0;
            if(!node_already_current) {node_motion_intervals(Nodes_uvm[no].Ti_current, ti_target, dilation, &table_view, dt_drift, dt_widen);}

            /* A pending kick is folded only when the node moves forward, as the host drift and the walk's
               read-only prediction both do: a node already at the target time keeps it pending. */
            invalid |= gpu_node_drift_apply(Nodes_uvm, Extnodes_uvm, no, ti_target,
                                           dt_drift, dt_widen, /*fold_kick=*/!node_already_current, max_kernel_radius);
            gpu_node_mirror_publish(mirror, k, no, Nodes_uvm, Extnodes_uvm);
        }, Kokkos::BOr<int>(bound_invalid));
        const int drift_error = gizmo_gpu_check_last_error("gpu_force_drift_nodes", n_gpu_nodes - kk_first);
        node_bound_invalid_report(&bound_invalid, "gpu_force_drift_nodes");
        if(drift_error || (kick_preflight && bound_invalid)) {return 2;}   /* a failed sweep is never certified */
    }
    /* The sweep drifted every node's AoS + SoA geometry to time1 → record
     * certification so a consumer can confirm the tree is current at time1
     * without re-sweeping. */
    gpu_gravity_soa_mark_drift_certified(time1);
    /* ⛔ ONLY the full-refresh variant answers the claims. The ordinary sweep
       (refresh_mirrors_already_current == 0) SKIPS precisely the advanced-but-
       unmirrored nodes the claims describe, so retiring the epoch there would
       discard them without the repair they were recorded for -- and the mirror
       would stay behind with nothing left to say so. */
    if(refresh_mirrors_already_current) {gpu_node_dirty_begin_epoch();}
    if(!kick_preflight) {mode_b_host_tree_refresh_nodes_from_device();}
    return 0;
#endif
}

/* Bring every node in `list` current at `time1` and publish its mirror -- the per-node work of the
 * full sweep, for the listed nodes only.  A node behind `time1` is drifted (folding a pending kick,
 * as the sweep does); one already at `time1` keeps any pending kick and only has its mirror
 * rewritten.  `base` and `cap` describe the mirror the indices address.  Returns 0 when every
 * listed node stands at `time1` with its mirror published, 1 when nothing may be relied on (an
 * index outside the mirror, a missing mirror or table) and the caller must sweep instead.
 * Its callers are the device tree update and the device kernel-length update, each bringing current exactly the
 * nodes it is about to change: `list` must be the claim list the caller wrote on the device, in its own scratch block.
 * It must never be handed the host's node dirty set, which is answered on the host
 * (gpu_node_dirty_bring_gravity_current) so that no kernel ever touches it.  It publishes no
 * whole-tree certificate: what it brings current is the listed set. */
extern "C" int gpu_device_node_list_bring_current(const int *list, int n, int base, int cap, integertime time1)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->len || !soa->node_ti || !soa->s || !soa->node_vs
            || !soa->bitflags || !soa->hmax || !soa->vmax) {return 1;}
    if(n < 0 || (n > 0 && !list)) {return 1;}
    if(n == 0) {return 0;}
    /* Whether every index lies inside the mirror is checked by the lanes themselves: the list was
       written on the device, and reading it back on the host first would move it there and back. */
    if(!list_index_outside_mirror_dev_) {
        list_index_outside_mirror_dev_ = (int *) gizmo_gpu_alloc_shared(sizeof(int), "node_list_index_flag");
        if(!list_index_outside_mirror_dev_) {return 1;}
    }
    int *index_outside = list_index_outside_mirror_dev_;
    *index_outside = 0;
    int *bound_invalid = node_bound_invalid_flag();   /* before any scratch below, so failing here leaves nothing behind */
    if(!bound_invalid) {return 1;}

    /* The same interpolator and the same table view the sweep uses. */
    struct DriftKickTableView table_view;
    if(drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &table_view) != 0) {return 1;}

    if(mirror_is_canonical(soa)) {
        /* Host AoS retired: the listed local nodes are brought current in the canonical mirror, with nothing
         * to publish.  A foreign index is not canonical there, so it is answered like one outside the mirror
         * (the caller sweeps, and the sweep runs the foreign range under its own lease). */
        const struct gpu_gravity_tree_soa_t m = *soa;
        const int n_local = (Numnodestree < cap) ? Numnodestree : cap;
        const integertime ti_mirror = time1;
        const double max_radius_mirror = (double) All.MaxKernelRadius;
        Kokkos::parallel_for("gpu_node_subset_bring_current_in_mirror", n, KOKKOS_LAMBDA(int i) {
            const int k = list[i] - base;
            if(k < 0 || k >= n_local) {Kokkos::atomic_store(index_outside, 1); return;}
            if(mirror_node_bring_current(m, k, ti_mirror, table_view, max_radius_mirror, false)) {Kokkos::atomic_store(bound_invalid, 1);}
        });
        Kokkos::fence();
        /* nothing is relied on after a device failure (the check requests the controlled stop) */
        if(gizmo_gpu_check_last_error("gpu_node_subset_bring_current_in_mirror", n) != 0) {return 1;}
        node_bound_invalid_report(bound_invalid, "gpu_node_subset_bring_current_in_mirror");
        return (*index_outside) ? 1 : 0;
    }

#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    /* Per-node dilation, host-computed as the sweep does it -- but for the LISTED nodes
     * only, which is the whole point of this path. */
    double *dilation_dev = (double *) gizmo_gpu_alloc_shared((size_t) n * sizeof(double), NULL);
    if(!dilation_dev) {return 1;}
#pragma omp parallel for schedule(static)
    for(int i = 0; i < n; i++) {   /* an index outside the mirror is reported by the kernel below, never read here */
        const int k = list[i] - base;
        dilation_dev[i] = (k >= 0 && k < cap) ? return_node_timestep_dilation_factor(list[i]) : 1.0;
    }
#endif

    struct NODE    *Nodes_uvm    = Nodes;
    struct extNODE *Extnodes_uvm = Extnodes;
    const struct gpu_node_mirror_ptrs_t mirror = gpu_node_mirror_ptrs(soa);
    const integertime ti_target = time1;
    const double max_kernel_radius = (double) All.MaxKernelRadius;

    /* One lane per listed node: independent O(1) work, no serial chain, so the second level
     * of parallelism this loop is asked for is over the list itself. */
    Kokkos::parallel_for("gpu_node_subset_bring_current", n, KOKKOS_LAMBDA(int i) {
        const int no = list[i];
        const int k  = no - base;
        if(k < 0 || k >= cap) {Kokkos::atomic_store(index_outside, 1); return;}
        if(Nodes_uvm[no].Ti_current != ti_target) {
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
            const double dilation = dilation_dev[i];
#else
            const double dilation = 1.0;
#endif
            double dt_drift, dt_widen;
            node_motion_intervals(Nodes_uvm[no].Ti_current, ti_target, dilation, &table_view, dt_drift, dt_widen);
            if(gpu_node_drift_apply(Nodes_uvm, Extnodes_uvm, no, ti_target,
                                    dt_drift, dt_widen, /*fold_kick=*/1, max_kernel_radius)) {Kokkos::atomic_store(bound_invalid, 1);}
        }
        gpu_node_mirror_publish(mirror, k, no, Nodes_uvm, Extnodes_uvm);
    });
    Kokkos::fence();
    gizmo_gpu_check_last_error("gpu_node_subset_bring_current", n);
    node_bound_invalid_report(bound_invalid, "gpu_node_subset_bring_current");
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(dilation_dev);
#endif
    return (*index_outside) ? 1 : 0;   /* an index outside the mirror: nothing listed may be relied on */
}

/* The list and drift mask may live in HIPSpace. The device reads the current
 * refinement centers through this translation unit's All mirror. */
extern "C" bool gpu_hmax_enqueue_tiny_claim_drift(const Kokkos::DefaultExecutionSpace &exec,
    const int *active, int nactive, const struct particle_data *particles, int *claimed, int cap, int depth,
    int stamp, integertime ti, GpuHmaxTinyGuard *status)
{
    const auto *soa = gpu_gravity_tree_soa();
    if(!soa || !mirror_is_canonical(soa) || !soa->father || !soa->ti_lastkicked || !soa->flag ||
       Numnodestree <= 0 || Numnodestree > gpu_gravity_tree_capacity()) {return false;}
    const auto tree = *soa;
    const bool current = gpu_gravity_tree_nodes_current_at(ti);
    DriftKickTableView tables;
    if(!current && drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &tables, false) != 0) {return false;}
    const int base = All.TreeNodeIndexBase, nodes = Numnodestree, particles_count = NumPart;
    const double max_radius = All.MaxKernelRadius;
    const int *father = Father;

    /* Inspect every potential raise ancestor, even when another row already
     * claimed it or it already stands at ti. Only scratch stamps change here. */
    Kokkos::parallel_for("gpu_hmax_tiny_claim_validate", Kokkos::RangePolicy<>(exec, 0, nactive),
        KOKKOS_LAMBDA(int idx) {
            const int i = active[idx];
            if(i < 0 || i >= particles_count) {Kokkos::atomic_store(&status->invalid, 1); return;}
            if(!(particles[i].Mass > 0)) {
                Kokkos::atomic_inc(&status->validated);
                return;
            }
            int node = father[i];
            bool claim_stale_prefix = true;
            for(int visited = 0; node >= 0; ++visited) {
                if(visited == depth) {Kokkos::atomic_store(&status->overflow, 1); return;}
                const int off = node - base;
                if(off < 0 || off >= nodes || tree.node_ti[off] < 0 || !mirror_kick_time_valid(tree, off, ti) ||
                   (current && tree.node_ti[off] != ti)) {
                    Kokkos::atomic_store(&status->invalid, 1);
                    return;
                }
                if(tree.node_ti[off] == ti) {claim_stale_prefix = false;}
                if(claim_stale_prefix && Kokkos::atomic_exchange(&tree.flag[off], stamp) != stamp) {
                    const int slot = Kokkos::atomic_fetch_add(&status->count, 1);
                    if(slot < cap) {claimed[slot] = node;}
                    else {Kokkos::atomic_store(&status->overflow, 1);}
                }
                node = tree.father[off];
            }
            Kokkos::atomic_inc(&status->validated);
        });
    if(!current) {
        Kokkos::parallel_for("gpu_hmax_tiny_drift", Kokkos::RangePolicy<>(exec, 0, cap),
            KOKKOS_LAMBDA(int idx) {
                if(status->invalid || status->overflow || status->validated != nactive || idx >= status->count) {return;}
                if(mirror_node_bring_current(tree, claimed[idx] - base, ti, tables, max_radius, false)) {
                    Kokkos::atomic_store(&status->drift_failed, 1);
                } else {
                    Kokkos::atomic_inc(&status->drifted);
                }
            });
    }
    return true;
}

extern "C" int gpu_hmax_enqueue_remote_claim_drift(const Kokkos::DefaultExecutionSpace &exec,
    const gpu_gravity_tree_soa_t &tree, const DomainHmaxPacked *records, int count,
    int *claimed, int cap, int depth, int base, int ntop, int stamp, integertime ti,
    bool certified, DriftKickTableView tables, double max_radius, GpuHmaxTinyGuard *status,
    bool &canonical_apply_started)
{
    Kokkos::parallel_for("gpu_hmax_remote_claim_validate", Kokkos::RangePolicy<>(exec, 0, count),
        KOKKOS_LAMBDA(int i) {
            int node = records[i].node;
            if(node < base || node - base >= ntop) {Kokkos::atomic_store(&status->invalid, 1); return;}
            if(tree.bitflags[node - base] & (1u << BITFLAG_DEPENDS_ON_LOCAL_ELEMENT)) {
                node = tree.father[node - base];
            }
            bool stale_prefix = !certified;
            for(int visited = 0; node >= 0; ++visited) {
                if(visited == depth) {Kokkos::atomic_store(&status->overflow, 1); return;}
                if(node < base || node - base >= ntop) {Kokkos::atomic_store(&status->invalid, 1); return;}
                const int k = node - base;
                if(tree.node_ti[k] < 0 || !mirror_kick_time_valid(tree, k, ti) ||
                   (certified && tree.node_ti[k] != ti)) {
                    Kokkos::atomic_store(&status->invalid, 1);
                    return;
                }
                /* The original claim stops at the first current or claimed node.
                 * Validation continues because the subsequent raise can go farther. */
                if(stale_prefix) {
                    if(tree.node_ti[k] == ti || Kokkos::atomic_exchange(&tree.flag[k], stamp) == stamp) {
                        stale_prefix = false;
                    } else {
                        const int slot = Kokkos::atomic_fetch_add(&status->count, 1);
                        if(slot < cap) {claimed[slot] = node;}
                        else {Kokkos::atomic_store(&status->overflow, 1);}
                    }
                }
                node = tree.father[k];
            }
            Kokkos::atomic_inc(&status->validated);
        });
    if(gpu_force_kick_peek_launch_error("gpu_hmax_remote_claim_validate", count)) {return 1;}
    if(certified) {return 0;}
    canonical_apply_started = true;
    Kokkos::parallel_for("gpu_hmax_remote_drift", Kokkos::RangePolicy<>(exec, 0, cap),
        KOKKOS_LAMBDA(int i) {
            if(status->invalid || status->overflow || status->validated != count || i >= status->count) {return;}
            if(mirror_node_bring_current(tree, claimed[i] - base, ti, tables, max_radius, false)) {
                Kokkos::atomic_store(&status->drift_failed, 1);
            } else {
                Kokkos::atomic_inc(&status->drifted);
            }
        });
    return gpu_force_kick_peek_launch_error("gpu_hmax_remote_drift", cap);
}

extern "C" bool gpu_force_kick_prepare_sparse_drift(DriftKickTableView &tables, bool certified)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();
    return certified || drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &tables, false) == 0;
}

extern "C" int gpu_force_kick_enqueue_sparse_drift(const Kokkos::DefaultExecutionSpace &exec,
    const gpu_gravity_tree_soa_t &mirror, const int *list, const int *pending, int cap,
    int base, int nodes, int nactive, integertime ti, unsigned char *drifted, bool certified,
    DriftKickTableView tables, double max_radius, ForceKickClaims *claims, bool &canonical_apply_started)
{
    Kokkos::parallel_for("gpu_force_kick_sparse_validate", Kokkos::RangePolicy<>(exec, 0, cap),
        KOKKOS_LAMBDA(int i) {
            if(claims->overflow || claims->rows != nactive || i >= claims->count) {return;}
            const int no = list[i];
            if(no < base || no - base >= nodes) {
                Kokkos::atomic_store(&claims->invalid, 1);
                return;
            }
            const int k = no - base;
            if((pending && pending[k] != 0) || !mirror_kick_time_valid(mirror, k, ti) ||
               (certified && mirror.node_ti[k] != ti)) {
                Kokkos::atomic_store(&claims->invalid, 1);
                return;
            }
            Kokkos::atomic_inc(&claims->validated);
        });
    if(gpu_force_kick_peek_launch_error("gpu_force_kick_sparse_validate", cap)) {
        return 1;
    }
    if(certified) {return 0;}
    canonical_apply_started = true;
    Kokkos::parallel_for("gpu_force_kick_sparse_drift", Kokkos::RangePolicy<>(exec, 0, cap),
        KOKKOS_LAMBDA(int i) {
            if(!claims->ready(nactive) || i >= claims->count) {return;}
            const int k = list[i] - base;
            if(drifted) {drifted[i] = mirror.node_ti[k] != ti;}
            if(mirror_node_bring_current(mirror, k, ti, tables, max_radius, false)) {
                Kokkos::atomic_store(&claims->drift_failed, 1);
            } else {
                Kokkos::atomic_inc(&claims->drifted);
            }
        });
    return gpu_force_kick_peek_launch_error("gpu_force_kick_sparse_drift", cap);
}

extern "C" int gpu_device_node_list_bring_current_device(const int *list, int n, integertime time1,
                                                        unsigned char *drifted, bool certified, bool &canonical_apply_started)
{
    if(n == 0) {return 0;}
    GIZMO_GPU_ENSURE_ALL_FRESH();
    auto *soa = gpu_gravity_tree_soa();
    const int base = All.TreeNodeIndexBase, count = Numnodestree;
    if(!list || !Nodes || !Extnodes || n < 0 || count > gpu_gravity_tree_capacity() ||
       !soa || !soa->len || !soa->node_ti || !soa->s || !soa->node_vs ||
       !soa->bitflags || !soa->hmax || !soa->vmax) {return 1;}
    if(mirror_is_canonical(soa)) {
        /* Host AoS retired: validate and drift the listed nodes in the canonical mirror (W65A, no node-array touch). */
        const struct gpu_gravity_tree_soa_t m = *soa;
        int bad_list = 0;
        Kokkos::parallel_reduce("gpu_node_device_list_validate_in_mirror", n, KOKKOS_LAMBDA(int i, int &bad) {
            const int k = list[i] - base;
            if(k < 0 || k >= count || !mirror_kick_time_valid(m, k, time1) || (certified && m.node_ti[k] != time1)) {bad |= 1;}
        }, Kokkos::BOr<int>(bad_list));
        if(gizmo_gpu_check_last_error("gpu_node_device_list_validate_in_mirror", n, -1, canonical_apply_started) != 0 || bad_list) {return 2;}
        if(certified) {return 0;}
        DriftKickTableView table_view;
        if(drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &table_view, false) != 0) {return 1;}
        const double max_radius = All.MaxKernelRadius;
        canonical_apply_started = true;
        Kokkos::parallel_reduce("gpu_node_device_list_drift_in_mirror", n, KOKKOS_LAMBDA(int i, int &bad) {
            const int k = list[i] - base;
            if(drifted) {drifted[i] = m.node_ti[k] != time1;}
            bad |= mirror_node_bring_current(m, k, time1, table_view, max_radius, false);
        }, Kokkos::BOr<int>(bad_list));
        if(gizmo_gpu_check_last_error("gpu_node_device_list_drift_in_mirror", n) != 0 || bad_list) {return 2;}
        return 0;
    }
    NODE *nodes = Nodes;
    extNODE *ext = Extnodes;
    const auto mirror = gpu_node_mirror_ptrs(soa);
    int invalid = 0;
    Kokkos::parallel_reduce("gpu_node_device_list_validate", n, KOKKOS_LAMBDA(int i, int &bad) {
        const int no = list[i];
        if(no < base || no - base >= count || !kick_node_time_valid(nodes[no], ext[no], time1) ||
           (certified && (nodes[no].Ti_current != time1 || mirror.node_ti[no - base] != time1))) {bad |= 1;}
    }, Kokkos::BOr<int>(invalid));
    if(gizmo_gpu_check_last_error("gpu_node_device_list_validate", n, -1, canonical_apply_started) != 0 || invalid) {return 2;}
    if(certified) {return 0;}

    DriftKickTableView table_view;
    if(drift_kick_table_mirror_refresh(&drift_kick_table_dev_, &table_view, false) != 0) {return 1;}
    const double max_radius = All.MaxKernelRadius;
    canonical_apply_started = true;
    Kokkos::parallel_reduce("gpu_node_device_list_drift", n, KOKKOS_LAMBDA(int i, int &bad) {
        const int no = list[i];
        const int k = no - base;
        const bool advance = nodes[no].Ti_current != time1;
        if(drifted) {drifted[i] = advance || mirror.node_ti[k] != time1;}
        if(advance) {
            const double dilation = return_node_timestep_dilation_factor_P(no, nodes);
            double dt_drift, dt_widen;
            node_motion_intervals(nodes[no].Ti_current, time1, dilation, &table_view, dt_drift, dt_widen);
            bad |= gpu_node_drift_apply(nodes, ext, no, time1, dt_drift, dt_widen, 1, max_radius);
        }
        gpu_node_mirror_publish(mirror, k, no, nodes, ext);
    }, Kokkos::BOr<int>(invalid));
    if(gizmo_gpu_check_last_error("gpu_node_device_list_drift", n) != 0 || invalid) {return 2;}
    return 0;
}

/* Publish the mirror of every listed node again, from its canonical state as it stands now (no drift).  For a caller that
 * brought a list current with gpu_device_node_list_bring_current and then changed those nodes' canonical fields (the
 * kernel-length update raises their bands, locally and from the other ranks): published after the last change, the mirror
 * holds what the host route's later publication of the nodes it drifted would.  `list` is the caller's device-written list, as for gpu_device_node_list_bring_current.  0 = done, 1 = no
 * mirror or an index outside it. */
extern "C" int gpu_device_node_list_publish(const int *list, int n, int base, int cap)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->len || !soa->node_ti || !soa->s || !soa->node_vs
            || !soa->bitflags || !soa->hmax || !soa->vmax) {return 1;}
    if(n < 0 || (n > 0 && !list)) {return 1;}
    if(n == 0) {return 0;}
    if(mirror_is_canonical(soa)) {return 0;}   /* host AoS retired: the mirror IS the canonical state */
    if(!list_index_outside_mirror_dev_) {
        list_index_outside_mirror_dev_ = (int *) gizmo_gpu_alloc_shared(sizeof(int), "node_list_index_flag");
        if(!list_index_outside_mirror_dev_) {return 1;}
    }
    int *index_outside = list_index_outside_mirror_dev_;
    *index_outside = 0;
    struct NODE    *Nodes_uvm    = Nodes;
    struct extNODE *Extnodes_uvm = Extnodes;
    const struct gpu_node_mirror_ptrs_t mirror = gpu_node_mirror_ptrs(soa);
    Kokkos::parallel_for("gpu_node_subset_publish", n, KOKKOS_LAMBDA(int i) {
        const int no = list[i];
        const int k  = no - base;
        if(k < 0 || k >= cap) {Kokkos::atomic_store(index_outside, 1); return;}
        gpu_node_mirror_publish(mirror, k, no, Nodes_uvm, Extnodes_uvm);
    });
    Kokkos::fence();
    gizmo_gpu_check_last_error("gpu_node_subset_publish", n);
    return (*index_outside) ? 1 : 0;
}

/* Bring just the nodes a recorder listed current at `ti`, instead of sweeping every node.
 *
 * The claimer is the host lazy drift, which advances a node's canonical state and leaves its
 * mirror behind.  A claim means this node needs attention before the next device gravity walk
 * at `ti`, and the node's OWN clock says which kind of attention (a node claimed in an earlier
 * step can stand behind `ti` again):
 *
 *   already at `ti`  -> the arithmetic is done; publish the mirror.  It does NOT fold a pending
 *                       kick, which is what the host does on a node it finds already current.
 *   behind `ti`      -> the same per-node drift the full sweep runs, folding the kick as the
 *                       sweep does, and then the same publication.
 *
 * Both branches go through the two shared units above, so the field set cannot drift apart from
 * the sweep's: a field added to the publisher is published here in the same edit.
 *
 * Host-resident node arrays are repaired by OpenMP. GPU builds stage those mirror values
 * for device scatter, so the CPU can leave the mirror pages resident on the device.
 *
 * Returns 0 when every listed node stands at `ti` with its mirror published, and 1 when the
 * caller must fall back to the full sweep -- the recorder's fail-safe fired, it overflowed, or
 * an index is outside the mirror.  There is no partial success: a nonzero return means nothing
 * here may be relied on, and the caller sweeps before any walk reads the tree. */
static int   *dirty_list_shared_     = NULL;
static size_t dirty_list_shared_cap_ = 0;

static struct {
    long long calls, nodes, scatter_calls;
    double fence_s, drift_s, pub_s, modeb_s;
} dirty_repair_diag_;

extern "C" void gpu_node_dirty_repair_diag(long long *calls, long long *nodes, double *fence_s,
                                           double *drift_s, double *pub_s, double *modeb_s,
                                           long long *scatter_calls)
{
    *calls = dirty_repair_diag_.calls;
    *nodes = dirty_repair_diag_.nodes;
    *fence_s = dirty_repair_diag_.fence_s;
    *drift_s = dirty_repair_diag_.drift_s;
    *pub_s = dirty_repair_diag_.pub_s;
    *modeb_s = dirty_repair_diag_.modeb_s;
    *scatter_calls = dirty_repair_diag_.scatter_calls;
}

#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
static GpuDirtyMirrorRecord *dirty_mirror_host_ = NULL, *dirty_mirror_dev_ = NULL;
static int dirty_mirror_cap_ = 0;

static void gpu_dirty_mirror_staging_release(void)
{
    /* Each scatter fences before returning, so no copy or kernel uses these buffers here. */
    gizmo_gpu_free_pinned_host(dirty_mirror_host_);
    gizmo_gpu_free_device_unfenced(dirty_mirror_dev_);
    dirty_mirror_host_ = dirty_mirror_dev_ = NULL;
    dirty_mirror_cap_ = 0;
}

static bool gpu_dirty_mirror_staging_reserve(int n)
{
    constexpr int max_records = (64u * 1024u * 1024u) / sizeof(GpuDirtyMirrorRecord);
    const int required = n < max_records ? n : max_records;
    if(required <= dirty_mirror_cap_) {return true;}
    const int grown = required + (required >> 2) + 256;
    const int capacity = grown < max_records ? grown : max_records;
    const size_t bytes = (size_t)capacity * sizeof(GpuDirtyMirrorRecord);
    auto *host = (GpuDirtyMirrorRecord *)gizmo_gpu_alloc_pinned_host(bytes, "dirty_mirror_host");
    if(!host) {return false;}
    auto *device = (GpuDirtyMirrorRecord *)gizmo_gpu_alloc_device(bytes, "dirty_mirror_device");
    if(!device) {gizmo_gpu_free_pinned_host(host); return false;}
    gpu_dirty_mirror_staging_release();
    dirty_mirror_host_ = host;
    dirty_mirror_dev_ = device;
    dirty_mirror_cap_ = capacity;
    return true;
}

static int gpu_dirty_mirror_publish_staged(const gpu_node_mirror_ptrs_t mirror, int n)
{
    using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    const size_t bytes = (size_t)n * sizeof(GpuDirtyMirrorRecord);
    const GpuDirtyMirrorRecord *records = dirty_mirror_dev_;
    const Kokkos::DefaultExecutionSpace exec;
    try {
        Kokkos::View<char *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged> device((char *)dirty_mirror_dev_, bytes);
        Kokkos::View<const char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unmanaged> host((const char *)dirty_mirror_host_, bytes);
        Kokkos::deep_copy(exec, device, host);
        Kokkos::parallel_for("gpu_node_dirty_mirror_scatter", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n),
                             KOKKOS_LAMBDA(const int i) {gpu_node_mirror_scatter(mirror, records[i]);});
        Kokkos::fence();
    } catch(...) {
        /* Drain the execution space before returning so staging buffers are safe to reuse. */
        try {
            Kokkos::fence();
        } catch(...) {
            endrun(929704);
        }
#if defined(KOKKOS_ENABLE_HIP)
        (void) hipGetLastError();
#elif defined(KOKKOS_ENABLE_CUDA)
        (void) cudaGetLastError();
#endif
        return 1;
    }
    return gizmo_gpu_check_last_error("gpu_node_dirty_mirror_scatter", n);
}
#endif

extern "C" int gpu_node_dirty_bring_gravity_current(integertime time1)
{
    /* ACQUIRE the claim phase before reading what it published, pairing with the fence inside
     * the claim itself. */
    Kokkos::memory_fence();
    const struct gpu_node_dirty_view_t v = gpu_node_dirty_view();
    if(!v.usable) {return 1;}

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->len || !soa->node_ti || !soa->s || !soa->node_vs
            || !soa->bitflags || !soa->hmax || !soa->vmax) {return 1;}

    const int n = v.count;
    if(n < 0 || n > v.cap) {return 1;}   /* an overflowed list names fewer nodes than were claimed */
    /* The claimers are host lazy drifts of the AoS, which take the host AoS lease first; a claim while the
     * lease is still unwritten cannot describe the canonical mirror, so the caller sweeps (which drifts in it). */
    if(n > 0 && mirror_is_canonical(soa)) {return 1;}
    for(int i = 0; i < n; i++) {
        const int k = v.list[i] - v.base;
        if(k < 0 || k >= v.cap) {return 1;}
    }

    if(n > 0) {
        const bool measure = ThisTask == 0;
        double phase_start = 0;
        if(gpu_tree_node_arrays_on_device()) {
            /* Node arrays live in device HBM: run the subset drift+publish on device using
             * a grow-only SharedSpace copy of v.list (readable by host dilation setup too). */
            if((size_t) n > dirty_list_shared_cap_ || !dirty_list_shared_) {
                if(dirty_list_shared_) {
                    Kokkos::fence();
                    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(dirty_list_shared_);
                    dirty_list_shared_ = NULL;
                    dirty_list_shared_cap_ = 0;
                }
                size_t cap_new = (size_t) n + ((size_t) n >> 2) + 256u;
                dirty_list_shared_ = (int *) gizmo_gpu_alloc_shared(cap_new * sizeof(int), "node_dirty_list_shared");
                if(!dirty_list_shared_) {return 1;}
                dirty_list_shared_cap_ = cap_new;
            }
            memcpy(dirty_list_shared_, v.list, (size_t) n * sizeof(int));
            if(measure) {phase_start = MPI_Wtime();}
            if(gpu_device_node_list_bring_current(dirty_list_shared_, n, v.base, v.cap, time1) != 0) {return 1;}
            if(measure) {
                const double now = MPI_Wtime();
                dirty_repair_diag_.drift_s += now - phase_start;
                phase_start = now;
            }
            mode_b_host_tree_sync_nodes_from_device(dirty_list_shared_, n, v.list);
        } else {
            if(let_foreign_aos_is_lazy()) {
                const int lo = All.TreeNodeIndexBase + MaxNodes;
                for(int i = 0; i < n; i++) {
                    if(v.list[i] >= lo && v.list[i] < lo + Numforeignnodes) {
                        if(let_ensure_foreign_aos_materialized() != 0) {return 1;}
                        break;
                    }
                }
            }
            /* The host now writes node records and mirror slots a kernel launched earlier may still
             * be writing; the device must be idle first. */
            if(measure) {phase_start = MPI_Wtime();}
            Kokkos::fence();
            if(measure) {dirty_repair_diag_.fence_s += MPI_Wtime() - phase_start;}

#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
            const bool staged = !gizmo_gpu_default_space_is_host() && gpu_dirty_mirror_staging_reserve(n);
            const int batch_size = staged ? dirty_mirror_cap_ : n;
#else
            const int batch_size = n;
#endif
            /* The same interpolator the sweep uses, over the host copy of the same tables. */
            const struct DriftKickTableView table_view = drift_kick_table_view_host();
            const struct gpu_node_mirror_ptrs_t mirror = gpu_node_mirror_ptrs(soa);

            /* Each listed node is independent O(1) work, so the threads split the list. */
            const double max_kernel_radius = (double) All.MaxKernelRadius;
            int bound_invalid = 0;
            for(int start = 0; start < n;) {
                const int count = n - start < batch_size ? n - start : batch_size;
                if(measure) {phase_start = MPI_Wtime();}
#pragma omp parallel for schedule(static) reduction(|:bound_invalid)
                for(int i = 0; i < count; i++) {
                    const int no = v.list[start + i];
                    if(Nodes[no].Ti_current != time1) {
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
                        const double dilation = return_node_timestep_dilation_factor(no);
#else
                        const double dilation = 1.0;
#endif
                        double dt_drift, dt_widen;
                        node_motion_intervals(Nodes[no].Ti_current, time1, dilation, &table_view, dt_drift, dt_widen);
                        bound_invalid |= gpu_node_drift_apply(Nodes, Extnodes, no, time1, dt_drift, dt_widen, /*fold_kick=*/1, max_kernel_radius);
                    }
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
                    if(staged) {
                        auto *record = new (dirty_mirror_host_ + i) GpuDirtyMirrorRecord;
                        gpu_node_mirror_pack(*record, mirror, no - v.base, Nodes[no], Extnodes[no]);
                        continue;
                    }
#endif
                    gpu_node_mirror_publish(mirror, no - v.base, no, Nodes, Extnodes);
                }
                /* Pack and drift share the OpenMP bracket. Publication measures the upload,
                 * scatter and completion fence separately, with no timers inside the loop. */
                if(measure) {
                    const double now = MPI_Wtime();
                    dirty_repair_diag_.drift_s += now - phase_start;
                    phase_start = now;
                }
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
                if(staged) {
                    if(gpu_dirty_mirror_publish_staged(mirror, count) != 0) {
                        node_bound_invalid_report(&bound_invalid, "gpu_node_list_bring_current");
                        mode_b_host_tree_sync_nodes(v.list, start + count);
                        return 1;
                    }
                    if(measure) {
                        dirty_repair_diag_.pub_s += MPI_Wtime() - phase_start;
                        dirty_repair_diag_.scatter_calls++;
                    }
                }
#endif
                start += count;
            }
            node_bound_invalid_report(&bound_invalid, "gpu_node_list_bring_current");
            if(measure) {phase_start = MPI_Wtime();}
            mode_b_host_tree_sync_nodes(v.list, n);
        }
        if(measure) {
            dirty_repair_diag_.modeb_s += MPI_Wtime() - phase_start;
            dirty_repair_diag_.calls++;
            dirty_repair_diag_.nodes += n;
        }
    }

    /* The claims are answered, so close the epoch: the generation bump invalidates every stamp
     * in O(1) and hands the recorder back to the host claimers for the rest of the step.  A node
     * drifted again afterwards must be able to re-claim, which is what resetting the cursor
     * alone would not allow.
     * This publishes NO whole-tree certificate: what has been brought current is the listed set,
     * and gpu_gravity_tree_nodes_current_at() keeps its global meaning. */
    gpu_node_dirty_begin_epoch();
    return 0;
}

extern "C" void gpu_force_drift_release(void)
{
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    gpu_dirty_mirror_staging_release();
#endif
    if(drift_kick_table_dev_) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(drift_kick_table_dev_);
        drift_kick_table_dev_ = NULL;
    }
    if(dirty_list_shared_) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(dirty_list_shared_); dirty_list_shared_ = NULL; dirty_list_shared_cap_ = 0;}
    if(list_index_outside_mirror_dev_) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(list_index_outside_mirror_dev_); list_index_outside_mirror_dev_ = NULL;}
    if(node_bound_invalid_dev_) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(node_bound_invalid_dev_); node_bound_invalid_dev_ = NULL;}
}

/* The ordinary sweep: advance whatever is behind, leave the rest alone. */
extern "C" int gpu_force_drift_nodes(integertime time1)
{
    return gpu_force_drift_nodes_ex(time1, 0);
}
