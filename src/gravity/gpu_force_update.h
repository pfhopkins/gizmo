#ifndef GIZMO_GPU_FORCE_UPDATE_H
#define GIZMO_GPU_FORCE_UPDATE_H

#include <stddef.h>
#include <stdint.h>

struct GpuPmFftGeometry {
    int grid;
    ptrdiff_t nx, x_first, ny, y_first;
    const ptrdiff_t *x_counts, *x_starts;
    const ptrdiff_t *y_slabs;   // {count, first} pairs in MPI rank order
};

struct GpuPmFftTimes {
    double h2d, fft_kern, mpi_a2a, d2h;
    double setup_s;
};

int gpu_pm_nonperiodic_rocfft_available();
// Collective on MPI_COMM_WORLD when available. A zero return leaves density intact for FFTW.
int gpu_pm_nonperiodic_convolve_rocfft(const GpuPmFftGeometry &geometry,
                                      void *density, const void *green, size_t real_bytes,
                                      int kernel_id, uint64_t generation, GpuPmFftTimes &times);

/* Update canonical SoA divVmax using newly frozen growth rates from host particles. */
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
bool gpu_raise_tree_radius_growth_from_host(const int *ids, int count);
#endif

#endif /* GIZMO_GPU_FORCE_UPDATE_H */

/* Shared single-source-of-truth canonical-mirror drift & receipt per-element helpers
 * for gpu_force_drift.cc (stock RangePolicy kernels) and gpu_force_update.cc (Wave 79W
 * 1-workgroup fused receipt kernels). Kept outside GIZMO_GPU_FORCE_UPDATE_H with its own
 * guard and explicit includes so non-Kokkos TUs (pm_nonperiodic.cc, forcetree_update.cc)
 * remain unaffected and include order cannot break compilation.
 * All helpers are static because gpu_all_mirror.h defines a per-TU static __device__ All. */
#if defined(GIZMO_GPU_MIRROR_DRIFT_INLINE) && !defined(GIZMO_GPU_MIRROR_DRIFT_INLINE_DEFINED)
#define GIZMO_GPU_MIRROR_DRIFT_INLINE_DEFINED

#include <string.h>
#include <Kokkos_Core.hpp>
#include "gpu_gravity_tree.h"
#include "../core/timestep_functions.h"
#include "gravtree_moment_kernel.h"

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
 * bounds through the shared node_hmax_drift, stamp the time. Nonzero: bounds set to the ceiling. */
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

/* Bring one local mirror slot to ti_target (a node already there keeps its pending kick). */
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

/* Per-element SSOT validation for sparse local/remote tree kicks. */
static KOKKOS_INLINE_FUNCTION void
gpu_force_kick_sparse_validate_one(int i, const struct gpu_gravity_tree_soa_t &mirror,
                                   const int *list, const int *pending, int base, int nodes,
                                   integertime ti, bool certified, struct ForceKickClaims *claims)
{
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
}

/* Per-element SSOT drift for sparse local/remote tree kicks. */
static KOKKOS_INLINE_FUNCTION void
gpu_force_kick_sparse_drift_one(int i, const struct gpu_gravity_tree_soa_t &mirror,
                                const int *list, int base, integertime ti,
                                unsigned char *drifted, const struct DriftKickTableView &tables,
                                double max_radius, struct ForceKickClaims *claims)
{
    const int k = list[i] - base;
    if(drifted) {drifted[i] = mirror.node_ti[k] != ti;}
    if(mirror_node_bring_current(mirror, k, ti, tables, max_radius, false)) {
        Kokkos::atomic_store(&claims->drift_failed, 1);
    } else {
        Kokkos::atomic_inc(&claims->drifted);
    }
}

/* Per-element SSOT claim + validate for local tiny hmax. */
static KOKKOS_INLINE_FUNCTION void
gpu_hmax_tiny_claim_one(int idx, const int *active, const struct particle_data *particles,
                        const int *father, const struct gpu_gravity_tree_soa_t &tree,
                        int *claimed, int cap, int depth, int base, int nodes, int particles_count,
                        int stamp, integertime ti, bool current, struct GpuHmaxTinyGuard *status)
{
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
}

/* Per-element SSOT claim + validate for remote hmax receipt. */
static KOKKOS_INLINE_FUNCTION void
gpu_hmax_remote_claim_one(int i, const struct DomainHmaxPacked *records,
                          const struct gpu_gravity_tree_soa_t &tree,
                          int *claimed, int cap, int depth, int base, int ntop,
                          int stamp, integertime ti, bool certified, struct GpuHmaxTinyGuard *status)
{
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
        /* Original claim stops at first current or claimed node; validation continues
         * because the subsequent raise can go farther. */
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
}

/* Per-element SSOT drift for claimed tiny/remote hmax nodes. */
static KOKKOS_INLINE_FUNCTION void
gpu_hmax_claimed_drift_one(int idx, const int *claimed, const struct gpu_gravity_tree_soa_t &tree,
                           int base, integertime ti, const struct DriftKickTableView &tables,
                           double max_radius, struct GpuHmaxTinyGuard *status)
{
    if(mirror_node_bring_current(tree, claimed[idx] - base, ti, tables, max_radius, false)) {
        Kokkos::atomic_store(&status->drift_failed, 1);
    } else {
        Kokkos::atomic_inc(&status->drifted);
    }
}

#endif /* GIZMO_GPU_MIRROR_DRIFT_INLINE */
