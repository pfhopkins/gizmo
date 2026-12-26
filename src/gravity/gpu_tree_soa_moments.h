#ifndef GIZMO_GPU_TREE_SOA_MOMENTS_H
#define GIZMO_GPU_TREE_SOA_MOMENTS_H

#include "gpu_gravity_tree.h"

/* Single source of truth for copying moment fields from SoA[k] into AoS NODE/extNODE. */
KOKKOS_INLINE_FUNCTION static void gpu_tree_soa_moments_to_aos(const struct gpu_gravity_tree_soa_t &soa,
                                                               struct NODE &node,
                                                               struct extNODE &ext, int k)
{
    node.u.d.mass     = (MyFloat) soa.mass[k];
    node.u.d.s        = Vec3<MyFloat>{(MyFloat) soa.s[k][0],
                                      (MyFloat) soa.s[k][1],
                                      (MyFloat) soa.s[k][2]};
    node.u.d.bitflags = soa.bitflags[k];
    node.N_part       = soa.N_part[k];
    node.maxsoft      = (MyFloat) soa.maxsoft[k];
    ext.vs            = Vec3<MyFloat>{(MyFloat) soa.node_vs[k][0],
                                      (MyFloat) soa.node_vs[k][1],
                                      (MyFloat) soa.node_vs[k][2]};
    ext.hmax          = (MyFloat) soa.hmax[k];
    ext.vmax          = (MyFloat) soa.vmax[k];
    ext.divVmax       = (MyFloat) soa.divVmax[k];
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    node.gasmass      = (MyFloat) soa.gasmass[k];
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    node.dustmass     = (MyFloat) soa.dustmass[k];
#endif
#ifdef RT_USE_GRAVTREE
    for(int b = 0; b < N_RT_FREQ_BINS; b++) {
        node.stellar_lum[b] = (MyFloat) soa.stellar_lum[(long)k * N_RT_FREQ_BINS + b];
    }
#ifdef CHIMES_STELLAR_FLUXES
    for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++) {
        node.chimes_stellar_lum_G0 [b] = soa.chimes_stellar_lum_G0 [(long)k * CHIMES_LOCAL_UV_NBINS + b];
        node.chimes_stellar_lum_ion[b] = soa.chimes_stellar_lum_ion[(long)k * CHIMES_LOCAL_UV_NBINS + b];
    }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    node.rt_source_lum_s   = Vec3<MyFloat>{(MyFloat) soa.rt_source_lum_s [k][0],
                                           (MyFloat) soa.rt_source_lum_s [k][1],
                                           (MyFloat) soa.rt_source_lum_s [k][2]};
    ext.rt_source_lum_vs   = Vec3<MyFloat>{(MyFloat) soa.rt_source_lum_vs[k][0],
                                           (MyFloat) soa.rt_source_lum_vs[k][1],
                                           (MyFloat) soa.rt_source_lum_vs[k][2]};
#endif
#ifdef SINK_PHOTONMOMENTUM
    node.sink_lum      = (MyFloat) soa.sink_lum[k];
    node.sink_lum_grad = Vec3<MyFloat>{(MyFloat) soa.sink_lum_grad[k][0],
                                       (MyFloat) soa.sink_lum_grad[k][1],
                                       (MyFloat) soa.sink_lum_grad[k][2]};
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    node.cr_injection  = (MyFloat) soa.cr_injection[k];
#endif
#ifdef SINK_CALC_DISTANCES
    node.sink_mass = (MyFloat) soa.sink_mass[k];
    node.sink_pos  = Vec3<MyFloat>{(MyFloat) soa.sink_pos[k][0],
                                   (MyFloat) soa.sink_pos[k][1],
                                   (MyFloat) soa.sink_pos[k][2]};
#if defined(SINK_NODE_MOTION_TRACKED)
    node.sink_vel  = Vec3<MyFloat>{(MyFloat) soa.sink_vel[k][0],
                                   (MyFloat) soa.sink_vel[k][1],
                                   (MyFloat) soa.sink_vel[k][2]};
#endif
#if defined(SPECIAL_POINT_MOTION)
    node.sink_acc  = Vec3<MyFloat>{(MyFloat) soa.sink_acc[k][0],
                                   (MyFloat) soa.sink_acc[k][1],
                                   (MyFloat) soa.sink_acc[k][2]};
#endif
#if defined(SINK_NODE_MOTION_TRACKED)
    node.N_SINK    = soa.N_SINK[k];
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    node.MaxFeedbackVel = (MyFloat) soa.MaxFeedbackVel[k];
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    for(int kk = 0; kk < 6; kk++) {
        node.tidal_tensorps_prevstep.data[kk] = (MyFloat) soa.tidal_tensorps[(long)k * 6 + kk];
    }
#endif
#ifdef DM_SCALARFIELD_SCREENING
    node.mass_dm = (MyFloat) soa.mass_dm[k];
    node.s_dm    = Vec3<MyFloat>{(MyFloat) soa.s_dm[k][0],
                                 (MyFloat) soa.s_dm[k][1],
                                 (MyFloat) soa.s_dm[k][2]};
    ext.vs_dm    = Vec3<MyFloat>{(MyFloat) soa.vs_dm[k][0],
                                 (MyFloat) soa.vs_dm[k][1],
                                 (MyFloat) soa.vs_dm[k][2]};
#endif
}

/* Single source of truth for copying a local node's time and pending-kick state from SoA[k]
 * into AoS NODE/extNODE (used by both whole-tree AoS materialization and targeted SoA-native
 * LET shortfall patching so the two never drift). */
KOKKOS_INLINE_FUNCTION static void gpu_tree_soa_writeback_time_and_kick(const struct gpu_gravity_tree_soa_t &soa,
                                                                        struct NODE &nd, struct extNODE &ex,
                                                                        int k, integertime ti_cur, int glob_flag)
{
    const bool kick = soa.dp && soa.ti_lastkicked && soa.flag && k < soa.hmax_per_type_cap;
    nd.Ti_current    = soa.node_ti ? soa.node_ti[k] : ti_cur;
    ex.dp            = kick ? soa.dp[k] : Vec3<MyDouble>{};
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    ex.rt_source_lum_dp = kick ? soa.rt_dp[k] : Vec3<MyDouble>{};
#endif
#ifdef DM_SCALARFIELD_SCREENING
    ex.dp_dm         = kick ? soa.dp_dm[k] : Vec3<MyDouble>{};
#endif
#ifdef SINK_NODE_MOTION_TRACKED
    ex.sink_dp       = kick ? soa.sink_dp[k] : Vec3<MyDouble>{};
#endif
    ex.Ti_lastkicked = kick ? soa.ti_lastkicked[k] : ti_cur;
    ex.Flag          = kick ? soa.flag[k] : glob_flag;
}

/* Single source of truth for packing a complete local AoS NODE + extNODE record from SoA[k]. */
KOKKOS_INLINE_FUNCTION static void gpu_tree_soa_pack_aos_node(const struct gpu_gravity_tree_soa_t &soa,
                                                              struct NODE &node, struct extNODE &ext,
                                                              int k, integertime ti, int flag, bool copy_hpt)
{
    node.center = soa.center[k];
    node.len = soa.len[k];
    node.u.d.sibling = soa.sibling[k];
    node.u.d.nextnode = soa.nextnode[k];
    node.u.d.father = soa.father[k];
    gpu_tree_soa_writeback_time_and_kick(soa, node, ext, k, ti, flag);
    const bool have_hpt = copy_hpt && soa.hmax_per_type && k < soa.hmax_per_type_cap;
    for(int t = 0; t < 6; ++t) {
        ext.hmax_per_type[t] = have_hpt ? soa.hmax_per_type[(size_t)k * 6 + t] : (MyFloat)0;
    }
    gpu_tree_soa_moments_to_aos(soa, node, ext, k);
}

#endif
