/* Mode B local neighbor walker — host-side range-walk.
 *
 * See header for design constraints. Returns LOCAL real P[] indices in
 * [0, ghost_get_num_local()) that may be neighbours once drifted to the current
 * time: a superset, since a particle's stored position may be stale.
 * mode_b_drift_and_filter_candidates reduces it to the exact set.
 *
 * SYMMETRIC tree walk prunes internal nodes by the per-type hmax bands
 * (Extnodes[no].hmax_per_type via mode_b_node_symmetric_radius); ONEWAY
 * prunes by h_q alone.
 *
 * The three public tree walks (mode_b_local_neighbor_walk / _walk_and_export /
 * _walk_from_start_nodes) are thin wrappers over the one shared traversal body
 * mode_b_walk_impl below — the same SSOT-body/many-wrappers shape legacy uses
 * (ngb.cc's 8 ngb_treefind_* over one codeblock).
 *
 * Periodic boundaries: handled via NEAREST_XYZ on the displacement.
 */

#include <memory>
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <new>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <Kokkos_Core.hpp>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/gpu_dispatch_templates.h"   /* gizmo_gpu_default_space_is_host */
#include "../declarations/gpu_error_check.h"
#include "../system/gpu_particles_arena.h"
#include "../core/timestep_functions.h"   /* motion_bound_widening, particle_motion_speed_bound, drift growth */
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
#include "../gravity/ags_functions.h"     /* ags_density_isactive_P, ags_return_minsoft_P */
#endif
#include "../gravity/forcetree.h"
#include "../gravity/gpu_gravity_tree.h"
#include "../gravity/force_node_drift_sync.h"  /* tree_node_bring_current */
#include "../gravity/gpu_gravity_tree.h"     /* gpu_node_dirty_view */
#include "../gravity/gpu_topology_finalize.h"  /* gpu_tree_node_arrays_on_device */
#include "ghost_writeback.h"      /* ghost_get_num_local */
#include "ghost_exchange_functions.h" /* gx_extended_overlap_wrap_and_test: canonical-wrap SSOT */
#include "gpu_neighbor_list.h"    /* gizmo_mark_lazy_drift_dirty_indices */
#include "mode_b_local_walker.h"
#include "source_reach_map.h"       /* exact routing at remote top leaves for symmetric exports */

namespace {
HostWalkShadowParticle *walk_shadow_data = nullptr;
int walk_shadow_capacity = 0;
int walk_shadow_count = 0;
int *walk_shadow_indices_dev = nullptr;
int walk_shadow_indices_capacity = 0;
uint64_t walk_shadow_dirty_epoch = 0;
uint64_t walk_shadow_synced_epoch = 0;

KOKKOS_INLINE_FUNCTION
void pack_walk_shadow_fields(HostWalkShadowParticle &dst, particle_data *particles, int i,
                             int comoving)
{
    const particle_data &p = particles[i];
    const int type = p.Type;
    uint16_t flags = 0;
    if(type < 0 || type >= 6) {
        flags = HOST_WALK_SHADOW_FLAG_GRAV_FALLBACK | HOST_WALK_SHADOW_FLAG_MODEB_FALLBACK;
    } else {
        if(type == 5 || p.Mass != p.GravitatingMass()) {flags |= HOST_WALK_SHADOW_FLAG_GRAV_FALLBACK;}
#ifdef CBE_INTEGRATOR_RAD_OWN_MESH
        if(CBE_INTEGRATOR_RAD_DOES_TYPE(type)) {flags |= HOST_WALK_SHADOW_FLAG_GRAV_FALLBACK;}
#endif
#ifdef RT_USE_GRAVTREE
        if((1u << type) & (RT_SOURCES)) {
            if(type == 4
#if defined(GALSF) && !defined(SINGLE_STAR_SINK_DYNAMICS)
               || is_galsf_stellar_candidate_type(type, comoving)
#elif defined(GALSF) && defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)
               || is_galsf_stellar_candidate_type(type, comoving)
#endif
#if defined(RADTRANSFER) || defined(NUCLEAR_NETWORK_NEUTRINOS)
               || type == 0
#endif
            ) {flags |= HOST_WALK_SHADOW_FLAG_RT_SOURCE;}
        }
#ifdef CHIMES_STELLAR_FLUXES
        if(is_galsf_stellar_candidate_type(type, comoving)) {flags |= HOST_WALK_SHADOW_FLAG_RT_SOURCE;}
#endif
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
        if(type == 4) {flags |= HOST_WALK_SHADOW_FLAG_GRAV_FALLBACK;}
#endif
#if defined(SPECIAL_POINT_MOTION) && defined(SINK_CALC_DISTANCES)
        if(type == SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES) {flags |= HOST_WALK_SHADOW_FLAG_GRAV_FALLBACK;}
#endif
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
        if(ags_density_solves_for_P(i, particles)) {flags |= HOST_WALK_SHADOW_FLAG_FORCE_SOFT_MISMATCH;}
#endif
    }
#if defined(COSMIC_RAY_SUBGRID_LEBRON) || defined(HERMITE_INTEGRATION) || \
    defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION) || defined(SINGLE_STAR_TIMESTEPPING) || \
    defined(GRAVITY_SPHERICAL_SYMMETRY) || defined(SPECIAL_POINT_WEIGHTED_MOTION)
    flags |= HOST_WALK_SHADOW_FLAG_GRAV_FALLBACK;
#endif
    (void)comoving;
    for(int k = 0; k < 3; ++k) {dst.Pos[k] = p.Pos[k];}
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
    for(int k = 0; k < 3; ++k) {dst.Vel[k] = p.Vel[k];}
#endif
    dst.Mass = p.Mass;
    dst.Softening = ForceSoftening_KernelRadius_P(i, particles);
    dst.KernelRadius = p.KernelRadius;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(ADAPTIVE_GRAVSOFT_FORALL)
    dst.AgsZeta = p.AGS_zeta;
#else
    dst.AgsZeta = 0;
#endif
    dst.Type = type;
    dst.Flags = flags;
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
    dst.AgsKernelRadius = p.AGS_KernelRadius;
#endif
}

void pack_walk_shadow_host_row(int i)
{
    HostWalkShadowParticle &dst = walk_shadow_data[i];
    pack_walk_shadow_fields(dst, P, i, All.ComovingIntegrationOn);
    __atomic_store_n(&dst.Ti_current, P[i].Ti_current, __ATOMIC_RELEASE);
}

void enqueue_walk_shadow_pack(const Kokkos::DefaultExecutionSpace &exec, const int *indices, int n,
                              int bound, const int *device_count)
{
    HostWalkShadowParticle *dst = walk_shadow_data;
    particle_data *particles = P;
    const int comoving = All.ComovingIntegrationOn;
    Kokkos::parallel_for("host_walk_shadow_pack", Kokkos::RangePolicy<>(exec, 0, n),
        KOKKOS_LAMBDA(int k) {
            if(device_count) {
                const int count = *device_count;
                if(k >= count || count > n || count >= bound / 2) {return;}
            }
            const int i = indices ? indices[k] : k;
            if(i >= 0 && i < bound) {
                pack_walk_shadow_fields(dst[i], particles, i, comoving);
                dst[i].Ti_current = particles[i].Ti_current;
            }
        });
}

bool pack_walk_shadow_device(const int *indices, int n, int bound)
{
    if(n <= 0) {return true;}
    using Mem = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    using DeviceTile = Kokkos::View<HostWalkShadowParticle*, GIZMO_KOKKOS_DEVICE_SPACE>;
    DeviceTile staging;
    using Exec = Kokkos::DefaultExecutionSpace;
    if constexpr (Kokkos::SpaceAccessibility<Exec, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible) {
        const Exec exec;
        HostWalkShadowParticle *dst = walk_shadow_data;
        particle_data *particles = P;
        const int comoving = All.ComovingIntegrationOn;
        try {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            if(!indices && n >= 4096 && n <= bound && !gizmo_gpu_default_space_is_host()) {
                const int tile = std::min(n, 262144);
                if(gizmo_device_has_room((size_t)tile * sizeof(HostWalkShadowParticle), 0.5)) {
                    try {
                        staging = DeviceTile(Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                                               "host_walk_shadow_staging"), tile);
                    } catch(const std::exception &) {}   /* direct pack below on allocation refusal */
                }
                if(staging.data()) {
                    auto *packed = staging.data();
                    using HostBytes = Kokkos::View<unsigned char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Mem>;
                    using DeviceBytes = Kokkos::View<const unsigned char*, GIZMO_KOKKOS_DEVICE_SPACE, Mem>;
                    for(int base = 0; base < n;) {
                        const int count = std::min(tile, n - base);
                        Kokkos::parallel_for("host_walk_shadow_pack_tile", Kokkos::RangePolicy<Exec>(exec, 0, count),
                            KOKKOS_LAMBDA(int k) {
                                const int i = base + k;
                                pack_walk_shadow_fields(packed[k], particles, i, comoving);
                                packed[k].Ti_current = particles[i].Ti_current;
                            });
                        const size_t bytes = (size_t)count * sizeof(HostWalkShadowParticle);
                        Kokkos::deep_copy(exec, HostBytes(reinterpret_cast<unsigned char *>(dst + base), bytes),
                                          DeviceBytes(reinterpret_cast<const unsigned char *>(packed), bytes));
                        base += count;
                    }
                    exec.fence("host_walk_shadow_pack");
                    return gizmo_gpu_check_last_error("host_walk_shadow_pack_tile", n, 0) == 0;
                }
            }
            enqueue_walk_shadow_pack(exec, indices, n, bound, nullptr);
            exec.fence("host_walk_shadow_pack");
            return gizmo_gpu_check_last_error("host_walk_shadow_pack", n, 0) == 0;
        } catch(...) {
            try {exec.fence("host_walk_shadow_pack_error");}
            catch(...) {}
        }
    }
    return false;
}
}

const HostWalkShadowParticle *host_walk_shadow_ptr(int *n_out)
{
    host_walk_shadow_ensure_current();
    /* Scatter loops may process more queries before their touched masses are gathered. */
    const int count = walk_shadow_count && !gx_motion_target_tracks_shadow() ? walk_shadow_count : 0;
    if(n_out) {*n_out = count;}
    return count ? walk_shadow_data : nullptr;
}

const HostWalkShadowParticle *host_walk_shadow_geometry_ptr(int *n_out)
{
    host_walk_shadow_ensure_current();
    if(n_out) {*n_out = walk_shadow_count;}
    return walk_shadow_count > 0 ? walk_shadow_data : nullptr;
}

HostWalkShadowParticle *host_walk_shadow_writable_ptr(int *n_out)
{
    if(n_out) {*n_out = walk_shadow_count;}
    return walk_shadow_count ? walk_shadow_data : nullptr;
}

int host_walk_shadow_is_populated(void)
{
    return walk_shadow_count > 0 ? 1 : 0;
}

void host_walk_shadow_invalidate(void)
{
    walk_shadow_count = 0;
    walk_shadow_synced_epoch = walk_shadow_dirty_epoch;
}

void host_walk_shadow_release(void)
{
    host_walk_shadow_invalidate();
    if(walk_shadow_data) {Kokkos::kokkos_free<GIZMO_KOKKOS_PINNED_HOST_SPACE>(walk_shadow_data);}
    if(walk_shadow_indices_dev) {gizmo_gpu_free_device(walk_shadow_indices_dev);}
    walk_shadow_data = nullptr;
    walk_shadow_capacity = 0;
    walk_shadow_indices_dev = nullptr;
    walk_shadow_indices_capacity = 0;
}

void host_walk_shadow_rebuild_all(void)
{
    host_walk_shadow_invalidate();
    if(!gizmo_particle_storage_is_device_resident() || !gizmo_gpu_memory_is_host_coherent()) {return;}
    const int n_local = ghost_get_num_local();
    if(n_local <= 0) {return;}
    if constexpr (!Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace,
                    GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible) {return;}
    if(n_local > walk_shadow_capacity) {
        if(walk_shadow_data) {Kokkos::kokkos_free<GIZMO_KOKKOS_PINNED_HOST_SPACE>(walk_shadow_data);}
        walk_shadow_data = nullptr;
        walk_shadow_capacity = 0;
        /* Leave room for small append-only changes between full rebuilds. */
        int capacity = n_local + std::min(std::max(16, n_local / 32), std::max(0, All.MaxPart - n_local));
        for(;;) {
            try {
                walk_shadow_data = static_cast<HostWalkShadowParticle *>(
                    Kokkos::kokkos_malloc<GIZMO_KOKKOS_PINNED_HOST_SPACE>(
                        "host_walk_shadow", (size_t)capacity * sizeof(HostWalkShadowParticle)));
            } catch(const std::exception &) {}
            if(walk_shadow_data) {walk_shadow_capacity = capacity; break;}
            if(capacity == n_local) {return;}
            capacity = n_local;
        }
    }
#ifdef GALSF_FB_THERMAL
    if(gx_motion_target_ensure(n_local) != 0) {return;}
#endif
    if(pack_walk_shadow_device(nullptr, n_local, n_local)) {
        walk_shadow_count = n_local;
        walk_shadow_synced_epoch = walk_shadow_dirty_epoch;
    }
}

void host_walk_shadow_mark_dirty_epoch(void)
{
    if(walk_shadow_count > 0) {++walk_shadow_dirty_epoch;}
}

void host_walk_shadow_ensure_current(void)
{
    if(walk_shadow_synced_epoch == walk_shadow_dirty_epoch) {return;}
    if(walk_shadow_count > 0) {
        host_walk_shadow_rebuild_all();
    } else {
        walk_shadow_synced_epoch = walk_shadow_dirty_epoch;
    }
}

void host_walk_shadow_ensure_built(void)
{
    host_walk_shadow_ensure_current();
    if(walk_shadow_count > 0 || gx_motion_target_tracks_shadow()) {return;}
    host_walk_shadow_rebuild_all();
}

void host_walk_shadow_update_particle(int i)
{
    if(i < 0 || i >= walk_shadow_count) {return;}
    pack_walk_shadow_host_row(i);
}

void host_walk_shadow_update_or_grow_indices(const int *idx, int n, int new_n_local)
{
    const int old_count = walk_shadow_count;
    if(old_count == 0 || (n == 0 && new_n_local == old_count)) {return;}
    if(n < 0 || (n > 0 && !idx) || new_n_local < old_count || new_n_local > walk_shadow_capacity ||
       (long long)n + (new_n_local - old_count) >= old_count / 4) {
        host_walk_shadow_invalidate();
        return;
    }
    for(int k = 0; k < n; ++k) {
        if(idx[k] < 0 || idx[k] >= new_n_local) {host_walk_shadow_invalidate(); return;}
        host_walk_shadow_update_particle(idx[k]);  /* The tail is packed below. */
    }
    for(int i = old_count; i < new_n_local; ++i) {pack_walk_shadow_host_row(i);}
    walk_shadow_count = new_n_local;
}

void host_walk_shadow_update_after_rearrange(int *touched, int n_touched, int new_n_local)
{
    const int old_count = walk_shadow_count;
    if(old_count == 0) {return;}
    if(new_n_local < 0 || new_n_local > walk_shadow_capacity || n_touched < 0 ||
       (n_touched > 0 && !touched)) {
        host_walk_shadow_invalidate();
        return;
    }

    /* Compact the caller's scratch list in place. The tail is packed separately. */
    const int retained = std::min(old_count, new_n_local);
    int n_retained = 0;
    for(int k = 0; k < n_touched; ++k) {
        const int i = touched[k];
        if(i >= 0 && i < retained) {touched[n_retained++] = i;}
    }
    if(n_retained == 0 && new_n_local <= old_count) {
        walk_shadow_count = new_n_local;
        return;
    }
    if(n_retained > 1) {
        std::sort(touched, touched + n_retained);
        n_retained = (int)(std::unique(touched, touched + n_retained) - touched);
    }
    const int max_count = std::max(old_count, new_n_local);
    if(max_count >= 16 && n_retained >= max_count / 4) {
        host_walk_shadow_invalidate();
        return;
    }
    for(int k = 0; k < n_retained; ++k) {pack_walk_shadow_host_row(touched[k]);}
    for(int i = old_count; i < new_n_local; ++i) {pack_walk_shadow_host_row(i);}
    walk_shadow_count = new_n_local;
}

void host_walk_shadow_validate_count(int expected_n_local)
{
    if(walk_shadow_count > 0 && walk_shadow_count != expected_n_local) {host_walk_shadow_invalidate();}
}

void host_walk_shadow_update_device_indices(const int *idx, int n)
{
    if(!walk_shadow_count || n <= 0) {return;}
    if(n >= walk_shadow_count / 2) {host_walk_shadow_invalidate(); return;}
    if(!pack_walk_shadow_device(idx, n, walk_shadow_count)) {
        host_walk_shadow_invalidate();
    }
}

bool host_walk_shadow_enqueue_device_indices(const int *idx, int n, const int *device_count)
{
    if(!walk_shadow_count || n <= 0 || (!device_count && n >= walk_shadow_count / 2)) {return true;}
    using Exec = Kokkos::DefaultExecutionSpace;
    if constexpr (Kokkos::SpaceAccessibility<Exec, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible) {
        try {
            enqueue_walk_shadow_pack(Exec{}, idx, n, walk_shadow_count, device_count);
            return true;
        } catch(...) {
            // The caller drains the same stream before reading or retrying.
        }
    }
    return false;
}

void host_walk_shadow_finish_enqueued(int n)
{
    if(walk_shadow_count && n > 0 && n >= walk_shadow_count / 2) {host_walk_shadow_invalidate();}
}

void host_walk_shadow_update_indices(const int *idx, int n)
{
    if(!walk_shadow_count || n <= 0) {return;}
    if(n >= walk_shadow_count / 2) {host_walk_shadow_invalidate(); return;}
    if(n >= 1024) {
        if(!idx) {
            host_walk_shadow_update_device_indices(nullptr, n);
            return;
        }
        if(n > walk_shadow_indices_capacity) {
            int *new_indices = static_cast<int *>(
                gizmo_gpu_alloc_device((size_t)n * sizeof(int), "host_walk_shadow_indices"));
            if(new_indices) {
                if(walk_shadow_indices_dev) {gizmo_gpu_free_device(walk_shadow_indices_dev);}
                walk_shadow_indices_dev = new_indices;
                walk_shadow_indices_capacity = n;
            }
        }
        if(n <= walk_shadow_indices_capacity &&
           gizmo_gpu_copy_to_device_staged(walk_shadow_indices_dev, idx, (size_t)n * sizeof(int)) &&
           pack_walk_shadow_device(walk_shadow_indices_dev, n, walk_shadow_count)) {return;}
    }
    for(int k = 0; k < n; ++k) {host_walk_shadow_update_particle(idx ? idx[k] : k);}
}

/* Public helper: per-j symmetric radius under policy. Delegates to the SSOT
 * per-particle wrapper in nlr_radius_policy.h, which owns the
 * AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE compile-flag gate. */
double mode_b_neighbor_symmetric_radius(int j, mode_b_radius_policy_t policy)
{
    return nlr_particle_symmetric_radius(P[j], policy);
}

static inline integertime mode_b_leaf_time(const HostWalkShadowParticle *shadow, int n, int j)
{
    const auto *leaf = host_walk_shadow_mode_b_leaf(shadow, n, j);
    return leaf ? leaf->Ti_current : P[j].Ti_current;
}

/* Predicate: does P[j], at its current position and radius, satisfy the query (pos, h_q) under
 * search_mode?  Applied only to particles already drifted to the current time. */
/* j_reach_scale: SYMMETRIC-mode multiplier on the j-side kernel radius
 * (1.0 = legacy). TURB_DIFF_DYNAMIC wide-filter loops pass
 * All.TurbDynamicDiffFac so the Mode B reach matches the Mode A scaled-
 * symmetric NGL. It is the TOTAL j-side scale, not one named factor: a caller
 * whose acceptance test applies further multipliers (ghost exchange folds its
 * safety factor in here) must include them, or the walk searches a smaller
 * neighbourhood than the caller then accepts from. */
static inline int mode_b_leaf_in_range(int j, const double pos[3], double h_q, unsigned int type_mask,
                                       int search_mode, mode_b_radius_policy_t radius_policy, double j_reach_scale,
                                       const HostWalkShadowParticle *leaf)
{
    const int type = leaf ? leaf->Type : P[j].Type;
    if(type < 0 || type >= 32 || !(type_mask & (1u << type))) {return 0;}
    double dx = (leaf ? leaf->Pos[0] : (double)P[j].Pos[0]) - pos[0];
    double dy = (leaf ? leaf->Pos[1] : (double)P[j].Pos[1]) - pos[1];
    double dz = (leaf ? leaf->Pos[2] : (double)P[j].Pos[2]) - pos[2];
    NEAREST_XYZ(dx, dy, dz, 1);
    double r2 = dx*dx + dy*dy + dz*dz;
    double cutoff = h_q;
    if(search_mode == MODE_B_SEARCH_SYMMETRIC) {
        /* Type-aware: only use h_j when it's physically meaningful for
         * j's type under the active radius_policy. For non-gas types
         * without AGS opt-in, h_j contribution is 0 and the test
         * collapses to ONEWAY r < h_q for that j.
         */
        double hj = (leaf ? host_walk_shadow_symmetric_radius(*leaf, radius_policy)
                          : mode_b_neighbor_symmetric_radius(j, radius_policy)) * j_reach_scale;
        if(hj > cutoff) cutoff = hj;
    }
    return r2 < cutoff * cutoff;
}

static inline int particle_passes(int j, const double pos[3], double h_q, unsigned int type_mask,
                                  int search_mode, mode_b_radius_policy_t radius_policy, double j_reach_scale,
                                  const HostWalkShadowParticle *leaf, bool tracks_shadow)
{
    if(!mode_b_leaf_in_range(j, pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale, leaf)) {return 0;}
    return (leaf && !tracks_shadow ? leaf->Mass : P[j].Mass) > 0;
}

/* The rule and its input gather are nlr_particle_symmetric_radius_after_drift_P (nlr_radius_policy.h). */
double nlr_particle_symmetric_radius_after_drift(int j, struct particle_data *P_arr,
                                                 mode_b_radius_policy_t radius_policy)
{
    return nlr_particle_symmetric_radius_after_drift_P(j, P_arr, kernel_radius_drift_max_growth_factor(),
                                                       All.MinKernelRadius, radius_policy);
}

/* The leaf test: whether P[j] can satisfy the query once drifted to the current time.  A particle
 * already current (particle_is_current) is tested exactly, before anything else is computed for it, so the
 * envelope below never sees one.  For one behind, the position the drift will give it is known
 * up to a small residual (particle_motion_envelope): that box is tested against the sphere its radius
 * can reach after the drift.  A particle whose motion cannot be bounded is kept: this test may only
 * over-include, and the drift that follows either handles it or stops on the invalid clock, rather
 * than discovery quietly narrowing around it. */
static inline int mode_b_leaf_may_pass(int j, const double pos[3], double h_q, unsigned int type_mask,
                                       int search_mode, mode_b_radius_policy_t radius_policy, double j_reach_scale,
                                       integertime ti_now, const struct DriftKickTableView *drift_tables,
                                       const HostWalkShadowParticle *leaf, bool tracks_shadow)
{
    const integertime leaf_time = leaf ? leaf->Ti_current : P[j].Ti_current;
    if(leaf_time == ti_now) {
        return mode_b_leaf_in_range(j, pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale, leaf) &&
               (tracks_shadow || (leaf ? leaf->Mass : P[j].Mass) > 0);
    }
    const int type = leaf ? leaf->Type : P[j].Type;
    if(type < 0 || type >= 32 || !(type_mask & (1u << type))) {return 0;}
    const bool stale_shadow = leaf && !tracks_shadow && leaf_time < ti_now;
    if(!((stale_shadow ? leaf->Mass : P[j].Mass) > 0)) {return 0;}
    double center[3], hw = 0.0;
    double reach = h_q;
    double drift_rounding = 0.0;
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
    if(stale_shadow && leaf_time >= 0 && host_walk_shadow_has_straight_drift(*leaf)) {
        const double dt = get_drift_factor_impl(leaf_time, ti_now, 1.0, drift_tables);
        const auto predicted = host_walk_shadow_drift_position(*leaf, dt);
        double moved = 0.0;
        for(int k = 0; k < 3; k++) {
            center[k] = predicted[k];
            if(!(center[k] - center[k] == 0.0)) {return 1;}
            moved = std::max(moved, fabs(center[k] - leaf->Pos[k]));
        }
        /* The residual width is zero. Keep the envelope's outward rounding allowance. */
        drift_rounding = motion_envelope_rounding_floor(center, moved);
        if(search_mode == MODE_B_SEARCH_SYMMETRIC) {
            int ags_solves = 0;
            double ags_radius = 0.0, ags_minsoft = 0.0;
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
            if(radius_policy & (MODE_B_RADIUS_GAS_AGS | MODE_B_RADIUS_NONGAS_AGS)) {
                ags_solves = (leaf->Flags & HOST_WALK_SHADOW_FLAG_FORCE_SOFT_MISMATCH) != 0;
                ags_radius = leaf->AgsKernelRadius;
                /* ags_return_minsoft_P uses the walk's current softening table. */
                ags_minsoft = All.ForceSoftening[type];
#ifndef ADAPTIVE_GRAVSOFT_FORALL
                ags_minsoft = DMIN(All.MinKernelRadius, ags_minsoft);
#endif
            }
#endif
            const double hj = nlr_symmetric_radius_after_drift_from_fields(
                type, leaf->KernelRadius, leaf->Softening, ags_solves, ags_radius, ags_minsoft,
                leaf->Softening, kernel_radius_drift_max_growth_factor(), All.MinKernelRadius,
                radius_policy) * j_reach_scale;
            if(hj > reach) {reach = hj;}
        }
    } else
#endif
    {
        if(particle_motion_envelope(j, P, CellP, ti_now, drift_tables, center, &hw) == PARTICLE_MOTION_UNBOUNDED) {return 1;}
        if(search_mode == MODE_B_SEARCH_SYMMETRIC) {
            const double hj = nlr_particle_symmetric_radius_after_drift(j, P, radius_policy) * j_reach_scale;
            if(hj > reach) {reach = hj;}
        }
    }
    /* The exact point-to-box distance: unlike a node, this box bounds one particle, so the circumsphere
       slack of the node test would only admit more drifts. */
    const double w = (hw + drift_rounding) + motion_envelope_test_slack(center, pos, reach);
    return gx_boxpair_overlap_wrap_and_test(center[0] - pos[0], center[1] - pos[1], center[2] - pos[2],
                                            w, w, w, reach, reach * reach);
}

/* Host-L3-only shadow pre-prune for raw_leaves_only walks (Wave 74W v2):
 * NEVER dereferences P[j] or CellP[j] (zero XNACK/HBM traffic on discrete GPUs).
 * When the host walk shadow has a valid leaf entry, prunes wrong-type leaves (e.g.
 * DM/stars on gas-only DensitySpec) and out-of-range current/straight-drift leaves
 * in 3-cycle L3; defers any missing-shadow or non-straight-drift stale leaf (return 1)
 * to the GPU HBM filter kernel. */
static inline int mode_b_raw_leaf_shadow_may_pass(
    int j, const double pos[3], double h_q, unsigned int type_mask,
    int search_mode, mode_b_radius_policy_t radius_policy, double j_reach_scale,
    integertime ti_now, const struct DriftKickTableView *drift_tables,
    const HostWalkShadowParticle *leaf, bool tracks_shadow)
{
    if(!leaf) {return 1;}
    const int type = leaf->Type;
    if(type < 0 || type >= 32 || !(type_mask & (1u << type))) {return 0;}
    if(leaf->Ti_current == ti_now) {
        return mode_b_leaf_in_range(j, pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale, leaf) &&
               (tracks_shadow || leaf->Mass > 0);
    }
    const bool stale_shadow = !tracks_shadow && leaf->Ti_current < ti_now;
    if(stale_shadow && !(leaf->Mass > 0)) {return 0;}
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
    if(stale_shadow && leaf->Ti_current >= 0 && host_walk_shadow_has_straight_drift(*leaf)) {
        return mode_b_leaf_may_pass(j, pos, h_q, type_mask, search_mode, radius_policy,
                                    j_reach_scale, ti_now, drift_tables, leaf, tracks_shadow);
    }
#endif
    (void)drift_tables;
    return 1;
}

/* Sphere-vs-AABB pruning test using a caller-supplied (possibly read-only predicted)
 * node box side length `node_len`. Returns 1 if the sphere of radius R centered at
 * pos overlaps the AABB defined by node center + 0.5*node_len.
 * Uses NEAREST_XYZ for periodic minimum image. */
static inline int sphere_aabb_overlap_center_len(const double pos[3],
                                                 const double center[3],
                                                 double node_len,
                                                 double R)
{
    /* Node open test.  Both the box wrap (including the shearing-box straddle
     * case) and the legacy acceptance geometry live in the shared predicate, so
     * this walk and the BVH/tile walks cannot drift apart.  A cube's
     * circumradius is 0.866*len, so the shared per-axis-half-width form
     * reproduces the legacy node bound exactly. */
    const double hw = 0.5 * node_len;
    return gx_extended_overlap_wrap_and_test(center[0] - pos[0],
                                             center[1] - pos[1],
                                             center[2] - pos[2],
                                             hw, hw, hw, R);
}

static inline int sphere_aabb_overlap_len(const double pos[3],
                                          const struct NODE *nop,
                                          double node_len,
                                          double R)
{
    const double center[3] = {(double)nop->center[0], (double)nop->center[1], (double)nop->center[2]};
    return sphere_aabb_overlap_center_len(pos, center, node_len, R);
}

/* Mode B SYMMETRIC effective radius for an internal node. Returns
 *   max over types-in-mask of Extnodes[no].hmax_per_type[t]
 * inflated by a slack factor. Per the invariant in allvars.h, each band is
 * already a conservative upper bound across every leaf-policy-selectable
 * radius source for that type — so node-prune does not need to know the
 * caller's radius_policy. Leaf-level predicate (mode_b_neighbor_symmetric_radius)
 * applies the exact policy. Over-opening here is safe (extra candidates
 * filter at the leaf); under-opening would be a correctness bug.
 *
 * Returns 0 if no requested type has a populated band (degenerates to ONEWAY
 * pruning, which is still correct given the leaf-level filter).
 *
 * Node-open slack: none is carried. A drift grows a particle's radius by at
 * most exp(KERNEL_RADIUS_DRIFT_MAX_LOG_CHANGE/NUMDIMS), and force_drift_node
 * grows the node's hmax and bands by aggregate_radius_bound applied to divVmax,
 * the largest growth rate (divergence times dilation factor) of any member whose radius a drift advances by it
 * (particle_radius_drifts_with_divergence_P): uncapped over the node's interval,
 * since a member may drift several times inside it. Over-search is safe (extra
 * candidates filter at the leaf); under-search is a correctness bug. */
/* MODE_B_NODE_H_SLACK is defined in mode_b_local_walker.h (SSOT for host walks and GPU sender prep). */

/* Read-only node box-length and SYMMETRIC per-type radius prediction at ti_now.
 *
 * Phase invariant: no concurrent node writer overlaps mode_b_walk_impl() (tree
 * builds, force_update_tree, force_update_hmax, and serial drifts run in disjoint
 * phases). Reading Ti_current via tree_node_ti_current_acquire() preserves the
 * release-store publication contract of any prior force_drift_node().
 *
 * Matches force_drift_node() / node_motion_advance() / node_hmax_drift() without
 * taking drift locks, writing device-resident Nodes[]/Extnodes[] over NVLink-C2C,
 * raising host_lazy_drift_ti, or dirtying the device SoA mirror: node_motion_fold_kick()
 * never alters center, len, vmax, divVmax, or hmax_per_type[]. */
static inline void mode_b_predict_node_bounds(int no,
                                              integertime ti_now,
                                              int oneway,
                                              unsigned int type_mask,
                                              double j_reach_scale,
                                              integertime *last_ti,
                                              double *last_dt_widen,
                                              double *len_out,
                                              double *node_h_out)
{
    const integertime node_ti = tree_node_ti_current_acquire(no);
    double len_now = (double) Nodes[no].len;
    double dt_widen = 0.0;
    if(node_ti != ti_now) {
        if(node_ti != *last_ti) {
            *last_ti = node_ti;
            *last_dt_widen = get_drift_factor_undilated(node_ti, ti_now);
        }
        dt_widen = *last_dt_widen;
        len_now = (double)(MyFloat)(len_now + TREE_NODE_WIDENING_DELTA((double)Extnodes[no].vmax, dt_widen));
    }
    *len_out = len_now;
    if(oneway) {
        *node_h_out = 0.0;
        return;
    }
    const double max_kr = (double) All.MaxKernelRadius;
    const double divvmax = (node_ti != ti_now) ? (double) Extnodes[no].divVmax : 0.0;
    double rmax = 0.0;
    int invalid = 0;
    for(int t = 0; t < 6; t++) {
        if(!(type_mask & (1u << t))) continue;
        double v = (double) Extnodes[no].hmax_per_type[t];
        if(!(v >= 0.0)) { invalid = 1; v = max_kr; }
        else if(node_ti != ti_now) {
#if defined(GENERAL_RELATIVITY) && (HYDRO_FIX_MESH_MOTION > 0)
            /* GR moving-mesh/MFV drifts gas KernelRadius from DtVolume rather than Particle_DivVel. */
            if(t == 0 && v > 0.0 && v < max_kr) { v = (double)(MyFloat) max_kr; }
            else
#endif
            if(v > 0.0) { v = (double)(MyFloat) aggregate_radius_bound(v, divvmax, dt_widen, max_kr, &invalid); }
        }
        if(v > rmax) rmax = v;
    }
    if(invalid) {
        printf("Task=%d node %d: its kernel-length bounds could not be grown (divVmax=%g over dt=%g); set to the ceiling\n",
               ThisTask, no, divvmax, dt_widen);
        fflush(stdout);
        endrun(90000103);
    }
    *node_h_out = rmax * (1.0 + MODE_B_NODE_H_SLACK) * j_reach_scale;
}

/* SYMMETRIC node-open reach: a SINGLE per-type band for BOTH candidate traversal
 * and targeted export (mode_b_node_symmetric_radius = max_{t in mask}
 * Extnodes[no].hmax_per_type[t]).  ONEWAY uses h_q (no band).
 *
 * Post-substrate (sink-radius cap + DomainNODE per-type exchange +
 * force_update_hmax post-density per-type exchange), this band is:
 *   - a conservative UPPER BOUND over every leaf-policy-selectable source per type
 *     (allvars.h invariant; the seed is capped at MaxKernelRadius and every kernel/
 *     AGS radius is <= MaxKernelRadius by construction, ForceSoftening seeded
 *     uncapped), so it DOMINATES every radius_policy -- the exact policy filter
 *     lives at the leaf (mode_b_neighbor_symmetric_radius), never the node band;
 *   - cross-rank-correct AND fresh on exactly the nodes the export walk descends:
 *     remote topleaves (DomainNODE pack/apply + force_update_hmax) and their
 *     INTERNAL_TOPLEVEL ancestors (gpu_topnode_moment_resum + post-density
 *     up-propagation) -- so it bounds every loop's j-side reach on remote peers
 *     and the sender never under-routes.
 * Box nesting (box_A superset box_child) + monotone band (band_A = max children)
 * => opening a remote topleaf T opens every ancestor of T, so no export is missed
 * (same strict-refinement guarantee as the LET cover tree).  Hence traversal
 * reach == export reach: ONE open predicate, no scalar/per-type dual path.  The
 * cand_out / export_out sinks choose WHERE a reached node is recorded (local
 * candidate vs remote-topleaf export).  They change the reach in one way only: a
 * walk with no candidate sink does not descend an opened LOCAL topleaf, since
 * nothing below it can export -- so such a walk also leaves the nodes there undrifted.
 *
 * (Historically the export decision used the gas-biased cross-rank SCALAR hmax and
 * a fused walk re-tested exports against it; the non-gas SYMMETRIC loops could not
 * be bounded by scalar hmax and stayed on broadcast.  The per-type band above now
 * covers them.) */

static inline void mode_b_predict_host_node_bounds(const ModeBHostNode &hn,
                                                   int no,
                                                   integertime ti_now,
                                                   int oneway,
                                                   unsigned int type_mask,
                                                   double j_reach_scale,
                                                   integertime *last_ti,
                                                   double *last_dt_widen,
                                                   double *len_out,
                                                   double *node_h_out)
{
    const integertime node_ti = (integertime) hn.ti_current;
    double len_now = hn.len;
    double dt_widen = 0.0;
    if(node_ti != ti_now) {
        if(node_ti != *last_ti) {
            *last_ti = node_ti;
            *last_dt_widen = get_drift_factor_undilated(node_ti, ti_now);
        }
        dt_widen = *last_dt_widen;
        len_now = (double)(MyFloat)(len_now + TREE_NODE_WIDENING_DELTA(hn.vmax, dt_widen));
    }
    *len_out = len_now;
    if(oneway) {
        *node_h_out = 0.0;
        return;
    }
    const double max_kr = (double) All.MaxKernelRadius;
    const double divvmax = (node_ti != ti_now) ? hn.divVmax : 0.0;
    double rmax = 0.0;
    int invalid = 0;
    for(int t = 0; t < 6; t++) {
        if(!(type_mask & (1u << t))) continue;
        double v = hn.hmax_per_type[t];
        if(!(v >= 0.0)) { invalid = 1; v = max_kr; }
        else if(node_ti != ti_now) {
#if defined(GENERAL_RELATIVITY) && (HYDRO_FIX_MESH_MOTION > 0)
            /* GR moving-mesh/MFV drifts gas KernelRadius from DtVolume rather than Particle_DivVel. */
            if(t == 0 && v > 0.0 && v < max_kr) { v = (double)(MyFloat) max_kr; }
            else
#endif
            if(v > 0.0) { v = (double)(MyFloat) aggregate_radius_bound(v, divvmax, dt_widen, max_kr, &invalid); }
        }
        if(v > rmax) rmax = v;
    }
    if(invalid) {
        printf("Task=%d node %d: its kernel-length bounds could not be grown (divVmax=%g over dt=%g); set to the ceiling\n",
               ThisTask, no, divvmax, dt_widen);
        fflush(stdout);
        endrun(90000103);
    }
    *node_h_out = rmax * (1.0 + MODE_B_NODE_H_SLACK) * j_reach_scale;
}

void mode_b_predict_topleaf_bounds(int leaf_node,
                                   const ModeBHostTreeView *hv,
                                   integertime ti_now,
                                   unsigned int type_mask,
                                   double j_reach_scale,
                                   integertime *last_ti,
                                   double *last_dt_widen,
                                   double center_out[3],
                                   double *len_out,
                                   double *node_h_out,
                                   double *vmax_out,
                                   double *divvmax_out)
{
    if(hv && leaf_node >= hv->tree_base && leaf_node - hv->tree_base < hv->num_nodes) {
        const ModeBHostNode &hn = hv->nodes[leaf_node - hv->tree_base];
        center_out[0] = hn.center[0];
        center_out[1] = hn.center[1];
        center_out[2] = hn.center[2];
        *vmax_out     = hn.vmax;
        *divvmax_out  = hn.divVmax;
        mode_b_predict_host_node_bounds(hn, leaf_node, ti_now, /*oneway=*/0, type_mask, j_reach_scale,
                                        last_ti, last_dt_widen, len_out, node_h_out);
    } else {   /* node arrays: leased by the caller before any threaded region (source_reach_map_build_split_prep) */
        const struct NODE *nop = &Nodes[leaf_node];
        center_out[0] = (double) nop->center[0];
        center_out[1] = (double) nop->center[1];
        center_out[2] = (double) nop->center[2];
        *vmax_out     = (double) Extnodes[leaf_node].vmax;
        *divvmax_out  = (double) Extnodes[leaf_node].divVmax;
        mode_b_predict_node_bounds(leaf_node, ti_now, /*oneway=*/0, type_mask, j_reach_scale,
                                   last_ti, last_dt_widen, len_out, node_h_out);
    }
}

/* -------------------------------------------------------------------------
 * Compact Host-DRAM Mode-B Tree View (active iff GPU_TREE_NODE_ARRAYS_PLACEMENT == 2
 * on a non-host Kokkos backend). Keeps pure host copies of local nodes (128 B/node)
 * and Nextnode[0..TreeParticleSlots+NTopleaves) so Mode-B host walks avoid NVLink-C2C
 * latency while canonical Nodes[]/Extnodes[] stay in device HBM for GPU tree passes.
 * ------------------------------------------------------------------------- */
namespace {
struct ModeBHostTreeState {
    std::vector<ModeBHostNode> nodes;    /* fallback host storage when GPU pack unavailable/OOM */
    std::unique_ptr<int[]> nextnode;
    std::unique_ptr<int[]> father;
    size_t next_capacity = 0, father_capacity = 0;
    /* Accessors and incremental updates use the active pinned or fallback backing. */
    ModeBHostNode *m_nodes    = nullptr;
    int           *m_nextnode = nullptr;
    int           *m_father   = nullptr;
    ModeBHostTreeView view{};
    long generation = -1;
    int valid = 0;
    uint64_t bound_epoch = 1;
};
struct ModeBTopTreeCache {
    std::vector<ModeBHostNode> nodes;
    long     generation  = -1;
    uint64_t bound_epoch = 0;
    int      tree_base   = 0;
    int      n_top       = 0;
    int      valid       = 0;
};
ModeBTopTreeCache g_top_tree;

ModeBHostTreeState g_host_tree;

static inline void host_tree_bump_bound_epoch(void)
{
    __atomic_add_fetch(&g_host_tree.bound_epoch, (uint64_t)1, __ATOMIC_RELEASE);
}

inline void host_tree_fill_node_from_canonical(ModeBHostNode &dst, int no)
{
    const struct NODE &nd = Nodes[no];
    const struct extNODE &ex = Extnodes[no];
    dst.center[0] = (double) nd.center[0];
    dst.center[1] = (double) nd.center[1];
    dst.center[2] = (double) nd.center[2];
    dst.len        = (double) nd.len;
    dst.vmax       = (double) ex.vmax;
    dst.ti_current = (long long) tree_node_ti_current_acquire(no);
    dst.nextnode   = nd.u.d.nextnode;
    dst.sibling    = nd.u.d.sibling;
    dst.bitflags   = nd.u.d.bitflags;
    dst.father     = nd.u.d.father;
    dst.divVmax    = (double) ex.divVmax;
    for(int t = 0; t < 6; t++) {dst.hmax_per_type[t] = (double) ex.hmax_per_type[t];}
    dst.hmax       = (double) ex.hmax;
}
} /* anonymous namespace */

void mode_b_host_tree_invalidate(bool invalidate_particles)
{
    if(invalidate_particles) {host_walk_shadow_invalidate();}
    grav_host_tree_invalidate();
    host_tree_bump_bound_epoch();
    nlr_mode_b_sym_step_cache_invalidate();
    g_host_tree.valid = 0;
    g_top_tree.valid = 0;
}

void mode_b_host_tree_free(void)
{
    grav_host_tree_free();
    host_tree_bump_bound_epoch();
    nlr_mode_b_sym_step_cache_invalidate();
    g_host_tree.valid = 0;
    g_host_tree.generation = -1;
    g_host_tree.m_nodes = nullptr;
    g_host_tree.m_nextnode = nullptr;
    g_host_tree.m_father = nullptr;
    g_host_tree.view = {};
    g_top_tree.valid = 0;
    g_top_tree.generation = -1;
    g_top_tree.n_top = 0;
    std::vector<ModeBHostNode>().swap(g_top_tree.nodes);
    gpu_mode_b_host_tree_free();
    std::vector<ModeBHostNode>().swap(g_host_tree.nodes);
    g_host_tree.nextnode.reset();
    g_host_tree.father.reset();
    g_host_tree.next_capacity = g_host_tree.father_capacity = 0;
}

static void mode_b_host_tree_build_impl(bool bump_epoch)
{
    if(bump_epoch) {
        host_tree_bump_bound_epoch();
        nlr_mode_b_sym_step_cache_invalidate();
    }
    if(!gpu_tree_node_arrays_on_device() && !gpu_tree_storage_on_device() && !gpu_gravity_tree_host_aos_stale()) {return;}
    if(!force_tree_is_allocated() || !Nodes_base || !Extnodes_base || !Nextnode || !Father ||
       Numnodestree <= 0 || All.TreeNodeIndexBase <= 0 || All.TreeParticleSlots <= 0 || NTopleaves < 0)
    {
        g_host_tree.valid = 0;
        return;
    }
    const long gen = force_treebuild_generation();
    const int tree_base  = All.TreeNodeIndexBase;
    const int num_nodes  = Numnodestree;
    const int tree_slots = All.TreeParticleSlots;
    const int ntopleaves = NTopleaves;
    const int n_part_copy = (NumPart < tree_slots) ? ((NumPart > 0) ? NumPart : 0) : tree_slots;

    g_host_tree.valid = 0;

    /* Fast path: GPU packs HBM-resident Nodes_base/Extnodes_base/Nextnode/Father directly
     * into grow-only pinned host buffers. */
    ModeBHostNode *gn = nullptr;
    int *gnx = nullptr, *gf = nullptr;
    if(gpu_mode_b_host_tree_pack(&gn, &gnx, &gf, num_nodes, tree_slots, ntopleaves, n_part_copy) == 0) {
        if(!g_host_tree.nodes.empty())    {std::vector<ModeBHostNode>().swap(g_host_tree.nodes);}
        g_host_tree.nextnode.reset();
        g_host_tree.father.reset();
        g_host_tree.next_capacity = g_host_tree.father_capacity = 0;
        g_host_tree.m_nodes         = gn;
        g_host_tree.m_nextnode      = gnx;
        g_host_tree.m_father        = gf;
        g_host_tree.view.nodes      = gn;
        g_host_tree.view.nextnode   = gnx;
        g_host_tree.view.father     = gf;
        g_host_tree.view.tree_base  = tree_base;
        g_host_tree.view.num_nodes  = num_nodes;
        g_host_tree.view.tree_slots = tree_slots;
        g_host_tree.view.particle_links = n_part_copy;
        g_host_tree.view.ntopleaves = ntopleaves;
        g_host_tree.generation      = gen;
        g_host_tree.valid           = 1;
        return;
    }

    /* A failed compact allocation can still use the published shared SoA
     * row by row. The host pack below is for a current legacy image. */
    if(gpu_gravity_tree_host_aos_stale()) {return;}
    try {
        g_host_tree.nodes.resize((size_t) num_nodes);
        const size_t next_len = (size_t) tree_slots + (size_t) ntopleaves;
        if(next_len > g_host_tree.next_capacity) {
            g_host_tree.nextnode.reset(new int[next_len]);
            g_host_tree.next_capacity = next_len;
        }
        if((size_t) tree_slots > g_host_tree.father_capacity) {
            g_host_tree.father.reset(new int[tree_slots]);
            g_host_tree.father_capacity = (size_t) tree_slots;
        }
    } catch(const std::bad_alloc &) {
        mode_b_host_tree_free();
        return;
    }

    ModeBHostNode *dst_nodes = g_host_tree.nodes.data();
    const struct NODE *src_nodes = Nodes_base;
    const struct extNODE *src_ext = Extnodes_base;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(num_nodes >= 4096)
#endif
    for(int k = 0; k < num_nodes; k++) {
        ModeBHostNode &dst = dst_nodes[k];
        const struct NODE &nd = src_nodes[k];
        const struct extNODE &ex = src_ext[k];
        dst.center[0]  = (double) nd.center[0];
        dst.center[1]  = (double) nd.center[1];
        dst.center[2]  = (double) nd.center[2];
        dst.len        = (double) nd.len;
        dst.vmax       = (double) ex.vmax;
        dst.ti_current = (long long) __atomic_load_n(&nd.Ti_current, __ATOMIC_ACQUIRE);
        dst.nextnode   = nd.u.d.nextnode;
        dst.sibling    = nd.u.d.sibling;
        dst.bitflags   = nd.u.d.bitflags;
        dst.father     = nd.u.d.father;
        dst.divVmax    = (double) ex.divVmax;
        for(int t = 0; t < 6; t++) {dst.hmax_per_type[t] = (double) ex.hmax_per_type[t];}
        dst.hmax       = (double) ex.hmax;
    }

    int *dst_next = g_host_tree.nextnode.get();
    int *dst_father = g_host_tree.father.get();
    const int *src_next = Nextnode;
    const int *src_father = Father;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_part_copy >= 65536)
#endif
    for(int i = 0; i < n_part_copy; i++) {
        dst_next[i] = src_next[i];
        dst_father[i] = src_father[i];
    }
    if(ntopleaves > 0) {
        memcpy(dst_next + tree_slots, src_next + tree_slots, (size_t) ntopleaves * sizeof(int));
    }

    g_host_tree.m_nodes         = g_host_tree.nodes.data();
    g_host_tree.m_nextnode      = g_host_tree.nextnode.get();
    g_host_tree.m_father        = g_host_tree.father.get();
    g_host_tree.view.nodes      = g_host_tree.m_nodes;
    g_host_tree.view.nextnode   = g_host_tree.m_nextnode;
    g_host_tree.view.father     = g_host_tree.m_father;
    g_host_tree.view.tree_base  = tree_base;
    g_host_tree.view.num_nodes  = num_nodes;
    g_host_tree.view.tree_slots = tree_slots;
    g_host_tree.view.particle_links = n_part_copy;
    g_host_tree.view.ntopleaves = ntopleaves;
    g_host_tree.generation      = gen;
    g_host_tree.valid           = 1;
}

void mode_b_host_walk_lease(void)
{
    /* Sparse Mode B walks can read the published SoA in place. */
}

static unsigned long long g_mode_b_lazy_materializations = 0;

unsigned long long mode_b_host_tree_lazy_materializations(void) {return g_mode_b_lazy_materializations;}

void mode_b_host_tree_build(void)
{
    mode_b_host_tree_build_impl(/*bump_epoch=*/true);
}

void mode_b_host_tree_ensure_for_host_fallback(void)
{
    if(mode_b_host_tree_view_if_ready() != nullptr) {return;}
#ifdef _OPENMP
    if(omp_in_parallel()) {return;}
#endif
    /* Pure lazy materialization of the already-current GPU tree: do NOT bump bound_epoch
     * or invalidate nlr_mode_b_sym_step_cache (mutations already bump bound_epoch). */
    mode_b_host_tree_build_impl(/*bump_epoch=*/false);
    if(mode_b_host_tree_view_if_ready()) {++g_mode_b_lazy_materializations;}
}

void mode_b_host_tree_ensure_for_host_fallback_if_worth(long work_count)
{
    /* Correctness guard for device-only raw-IPC tree slabs: sparse host fallback walks
     * (mode_b_walk_from_start_nodes / sparse_soa SoA nextnode read) dereference
     * gpu_gravity_tree_soa()->nextnode directly when hv == nullptr, which faults on
     * raw-IPC slabs unless the host view is materialized. */
    if(work_count >= MODE_B_HOST_PACK_MIN_QUERIES || (work_count > 0 && gpu_gravity_tree_slabs_are_raw_ipc())) {
        mode_b_host_tree_ensure_for_host_fallback();
    }
}

static inline const ModeBHostNode *mode_b_read_node(const ModeBHostTreeView *view,
                                                   bool sparse_soa, int slot,
                                                   ModeBHostNode &scratch)
{
    if(slot < 0 || slot >= Numnodestree) {return nullptr;}
    if(view) {return view->nodes + slot;}
    if(!sparse_soa) {return nullptr;}
    gpu_mode_b_read_node_soa(&scratch, slot);
    return &scratch;
}

const ModeBHostTreeView *mode_b_host_tree_view_if_ready(void)
{
    if(!g_host_tree.valid || !g_host_tree.m_nodes || !g_host_tree.m_nextnode || !g_host_tree.m_father) {return nullptr;}
    if(g_host_tree.generation != force_treebuild_generation() ||
       g_host_tree.view.tree_base != All.TreeNodeIndexBase ||
       g_host_tree.view.num_nodes != Numnodestree ||
       g_host_tree.view.tree_slots != All.TreeParticleSlots ||
       g_host_tree.view.ntopleaves != NTopleaves ||
       g_host_tree.view.particle_links < ghost_get_num_local())
    {
        return nullptr;
    }
    return &g_host_tree.view;
}

bool mode_b_host_tree_has_pinned_nodes(void)
{
    const auto *view = mode_b_host_tree_view_if_ready();
    return view && view->nodes != g_host_tree.nodes.data();
}

int mode_b_host_tree_mutable_view_if_ready(ModeBHostTreeMutableView *out)
{
    if(!out || mode_b_host_tree_view_if_ready() == nullptr) {return 0;}
    out->nodes      = g_host_tree.m_nodes;
    out->nextnode   = g_host_tree.m_nextnode;
    out->father     = g_host_tree.m_father;
    out->tree_base  = g_host_tree.view.tree_base;
    out->num_nodes  = g_host_tree.view.num_nodes;
    out->tree_slots = g_host_tree.view.tree_slots;
    out->particle_links = g_host_tree.view.particle_links;
    out->ntopleaves = g_host_tree.view.ntopleaves;
    return 1;
}

void mode_b_host_tree_swap_father(int a, int b)
{
    host_tree_bump_bound_epoch();
    nlr_mode_b_sym_step_cache_invalidate();
    if(!g_host_tree.valid || !g_host_tree.m_father || a == b) {return;}
    if(a < 0 || a >= g_host_tree.view.particle_links || b < 0 || b >= g_host_tree.view.particle_links) {
        mode_b_host_tree_invalidate();
        return;
    }
    const int tmp = g_host_tree.m_father[a];
    g_host_tree.m_father[a] = g_host_tree.m_father[b];
    g_host_tree.m_father[b] = tmp;
}

void mode_b_host_tree_sync_node(int no)
{
    host_tree_bump_bound_epoch();
    nlr_mode_b_sym_step_cache_invalidate();
    if(gpu_gravity_tree_host_aos_stale()) {
        const int off = no - All.TreeNodeIndexBase;
        if(mode_b_host_tree_view_if_ready() && off >= 0 && off < Numnodestree) {
            gpu_mode_b_read_node_soa(g_host_tree.m_nodes + off, off);
        }
        /* The optional gravity view also carries fields such as type bits. */
        grav_host_tree_invalidate();
        return;
    }
    grav_host_tree_sync_node(no);
    if(!g_host_tree.valid || !g_host_tree.m_nodes || !Nodes || !Extnodes) {return;}
    const int off = no - g_host_tree.view.tree_base;
    if(off < 0 || off >= g_host_tree.view.num_nodes) {return;}
    host_tree_fill_node_from_canonical(g_host_tree.m_nodes[off], no);
}

static void host_tree_sync_canonical_nodes(const int *nodes, int n, bool include_grav)
{
    if(include_grav) {grav_host_tree_sync_nodes(nodes, n);}
    if(!g_host_tree.valid || !g_host_tree.m_nodes || !nodes || n <= 0 || !Nodes || !Extnodes) {return;}
    if(!gpu_gravity_tree_ensure_host_aos("mode_b_host_tree_sync_canonical")) {mode_b_host_tree_invalidate(); return;}
    const int base = g_host_tree.view.tree_base;
    const int num  = g_host_tree.view.num_nodes;
    ModeBHostNode *const dst = g_host_tree.m_nodes;
#ifdef _OPENMP
    bool parallel = false;
    if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n)) {
        /* The dirty recorder admits each node once per epoch via its atomic per-node stamp.
         * Dirty repair may also pass a prefix after a failed scatter. Each iteration writes
         * only its own mirror slot, including the time stamp and per-type bounds. Host
         * ancestor-update lists and device raise lists can repeat nodes, so use serial copies
         * for lists whose uniqueness we cannot establish here. */
        const auto dirty = gpu_node_dirty_view();
        parallel = dirty.usable && nodes == dirty.list && n <= dirty.count && n <= dirty.cap;
    }
#pragma omp parallel for schedule(static) if(parallel)
#endif
    for(int k = 0; k < n; k++) {
        const int no = nodes[k];
        const int off = no - base;
        if(off >= 0 && off < num) {
            host_tree_fill_node_from_canonical(dst[off], no);
        }
    }
}

void mode_b_host_tree_sync_nodes(const int *nodes, int n, bool include_grav)
{
    host_tree_bump_bound_epoch();
    nlr_mode_b_sym_step_cache_invalidate();
    host_tree_sync_canonical_nodes(nodes, n, include_grav);
}

void mode_b_host_tree_sync_nodes_from_device(const int *node_list_dev, int n, const int *node_list_host, bool include_grav)
{
    host_tree_bump_bound_epoch();
    nlr_mode_b_sym_step_cache_invalidate();
    if(include_grav) {grav_host_tree_sync_nodes_from_device(node_list_dev, n, node_list_host);}
    if(mode_b_host_tree_view_if_ready() == nullptr || !node_list_dev || n <= 0) {return;}
    if(gpu_mode_b_host_tree_sync_nodes_device(g_host_tree.m_nodes, node_list_dev, n,
                                              g_host_tree.view.tree_base, g_host_tree.view.num_nodes) != 0)
    {
        if(node_list_host) {
            host_tree_sync_canonical_nodes(node_list_host, n, false);
        } else {
            mode_b_host_tree_invalidate(false);
        }
    }
}

void mode_b_host_tree_publish_unique_kicks(const int *full, int nfull,
                                          const ModeBNodeKickPatch *patches, int npatch)
{
    mode_b_host_tree_note_bound_change();
    if(nfull + npatch == 0 || !mode_b_host_tree_view_if_ready()) {return;}
    if(gpu_mode_b_host_tree_publish_unique_kicks(g_host_tree.m_nodes, g_host_tree.view.tree_base,
                                                g_host_tree.view.num_nodes, full, nfull, patches, npatch) != 0) {
        mode_b_host_tree_invalidate();
    }
}

void mode_b_host_tree_refresh_nodes_from_host(void)
{
    mode_b_host_tree_note_bound_change();
    if(!mode_b_host_tree_view_if_ready()) {return;}
    if(!gpu_gravity_tree_ensure_host_aos("mode_b_host_tree_refresh_from_host")) {mode_b_host_tree_invalidate(); return;}
    const int base = g_host_tree.view.tree_base;
    const int n = g_host_tree.view.num_nodes;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n))
#endif
    for(int k = 0; k < n; k++) {host_tree_fill_node_from_canonical(g_host_tree.m_nodes[k], base + k);}
}

void mode_b_host_tree_refresh_nodes_from_device(bool optional)
{
    host_tree_bump_bound_epoch();
    nlr_mode_b_sym_step_cache_invalidate();
    /* Do NOT invalidate GravHostTreeView here: callers are gpu_force_drift_nodes() (which
     * only advances node times already predicted read-only by grav_host_predict_node),
     * gpu_force_update_hmax() (gravity does not read hmax), and gpu_force_kick() (which
     * handles GravHostTreeView sync/invalidation directly via claim_list_dev). */
    if(mode_b_host_tree_view_if_ready() == nullptr) {return;}
    if(gpu_mode_b_host_tree_refresh_all_nodes(g_host_tree.m_nodes, g_host_tree.view.num_nodes, optional) != 0)
    {
        mode_b_host_tree_invalidate(false);
    }
}

void mode_b_host_tree_on_insert(int iparent, int ichild, int next_after_parent,
                                int father, int ptype, double htmp, double new_hmax)
{
    host_tree_bump_bound_epoch();
    nlr_mode_b_sym_step_cache_invalidate();
    grav_host_tree_sync_node(father);
    if(!g_host_tree.valid || !g_host_tree.m_nodes || !g_host_tree.m_nextnode || !g_host_tree.m_father) {return;}
    if(iparent < 0 || iparent >= g_host_tree.view.particle_links ||
       ichild < 0 || ichild >= g_host_tree.view.tree_slots || ichild > g_host_tree.view.particle_links)
    {
        mode_b_host_tree_invalidate();
        return;
    }
    g_host_tree.m_nextnode[iparent] = ichild;
    g_host_tree.m_nextnode[ichild]  = next_after_parent;
    g_host_tree.m_father[ichild]    = father;
    if(ichild == g_host_tree.view.particle_links) {++g_host_tree.view.particle_links;}
    const int off = father - g_host_tree.view.tree_base;
    if(off >= 0 && off < g_host_tree.view.num_nodes) {
        ModeBHostNode &hn = g_host_tree.m_nodes[off];
        if(new_hmax > hn.hmax) {hn.hmax = new_hmax;}
        if(ptype >= 0 && ptype < 6 && htmp > hn.hmax_per_type[ptype]) {hn.hmax_per_type[ptype] = htmp;}
    }
}

uint64_t mode_b_host_tree_bound_epoch(void)
{
    return __atomic_load_n(&g_host_tree.bound_epoch, __ATOMIC_ACQUIRE);
}

void mode_b_host_tree_note_bound_change(void)
{
    /* Do NOT invalidate GravHostTreeView here: force_update_tree() and hmax/motion-bound
     * routines call this on every step after already syncing every mutated gravity node
     * via mode_b_host_tree_sync_node*(). Topology pointer rewrites in merge_split.cc
     * invalidate GravHostTreeView directly. */
    host_tree_bump_bound_epoch();
    nlr_mode_b_sym_step_cache_invalidate();
}

/* Build the topleaf reverse map from the DomainNodeIndex SSOT (never from a
 * slot-layout assumption). Sized to the max observed offset; entries outside
 * any topleaf stay -1. O(NTopleaves). */
void ModeBTopleafMap::build(void)
{
    const int tree_base = All.TreeNodeIndexBase;
    int max_off = -1;
    for(int i = 0; i < NTopleaves; i++) {
        const int off = DomainNodeIndex[i] - tree_base;
        if(off < 0) { topnode_map_size = 0; return; }   /* malformed map: disable topleaf detection (walk still exports via pseudo branch) */
        if(off > max_off) max_off = off;
    }
    topnode_map_size = max_off + 1;
    leaf_of_topnode.assign(topnode_map_size, -1);
    for(int i = 0; i < NTopleaves; i++) {
        leaf_of_topnode[DomainNodeIndex[i] - tree_base] = i;
    }
}

/* DomainNodeIndex is written only by a tree build, and every successful build advances
 * force_treebuild_generation(), so the map is rebuilt once per build instead of on every call. */
const ModeBTopleafMap &mode_b_topleaf_map_current(void)
{
    static ModeBTopleafMap map;
    static long built_generation = -1;
    static int built_ntopleaves = -1, built_tree_base = -1;
    const long generation = force_treebuild_generation();
    if(generation != built_generation || NTopleaves != built_ntopleaves || All.TreeNodeIndexBase != built_tree_base) {
        map.build();
        built_generation = generation;
        built_ntopleaves = NTopleaves;
        built_tree_base = All.TreeNodeIndexBase;
    }
    source_reach_map_prepare();
    return map;
}

/* Shared traversal body (SSOT for all three public tree walks).
 *
 * Walks from `start_no`. Local real-particle matches are appended to `cand_out`
 * (nullptr = do not collect). At every remote pseudo-node reached, if
 * `export_out != nullptr` the owner peer + node's DomainNodeIndex is recorded
 * (legacy mode==0 targeted export, ngb_codeblock_after_condition_unthreaded.h:
 * 19-67; modern symbol form matches gravity/forcetree.cc:2173-2210). If
 * `stop_at_toplevel` (legacy mode==1 receiver), the walk returns when it
 * re-enters the top-level tree — the exported subtree is exhausted
 * (after_condition_unthreaded.h:74-81).
 *
 * SYMMETRIC internal-node pruning uses the per-type hmax bands
 * (mode_b_node_symmetric_radius); ONEWAY prunes by h_q alone. A remote top
 * leaf is opened on this rank's copy of its owner's bands, which
 * force_update_hmax exchanges; the shipped query is answered with the owner's
 * own bands. */
static void mode_b_walk_impl(const double pos[3],
                             double h_q,
                             unsigned int type_mask,
                             int search_mode,
                             mode_b_radius_policy_t radius_policy,
                             double j_reach_scale,
                             int start_no,
                             bool stop_at_toplevel,
                             std::vector<int>* cand_out,
                             const ModeBTopleafMap* topleaf_map,
                             ModeBExportSink* export_out,
                             bool raw_leaves_only = false,
                             ModeBRawShadowPolicy shadow_policy = ModeBRawShadowPolicy::RefreshExisting)
{
    if(All.TreeNodeIndexBase <= 0 || Nodes == NULL || Nextnode == NULL) return;
    const int num_local = ghost_get_num_local();
    const int tree_base  = All.TreeNodeIndexBase;
    const int tree_slots = All.TreeParticleSlots;
    const int pseudo_start = tree_base + MaxNodes + MaxForeignNodes;
    const int oneway = (search_mode == MODE_B_SEARCH_ONEWAY);
    const integertime ti_now = All.Ti_Current;
    const struct DriftKickTableView drift_tables = drift_kick_table_view_host();
    const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready();
    const bool sparse_soa = !hv && gpu_gravity_tree_host_aos_stale();
    /* A symmetric export decision consults the source-reach map, keyed by the query's own top leaf. */
    const int reach_map_leaf = (export_out && !oneway && !sparse_soa) ? source_reach_map_query_leaf(pos) : -1;
    int shadow_n = 0;
    /* Raw no-refresh mode never asks for leaf fields. A null shadow takes
     * mode_b_raw_leaf_shadow_may_pass's immediate conservative return 1,
     * avoiding BOTH shadow refresh and any host P[] leaf-field fallback. */
    const bool ignore_raw_shadow = raw_leaves_only &&
        shadow_policy == ModeBRawShadowPolicy::IgnoreForConservativeRaw;
    const auto *walk_shadow = ignore_raw_shadow ? nullptr : host_walk_shadow_geometry_ptr(&shadow_n);
    const bool tracks_shadow = gx_motion_target_tracks_shadow();
    integertime last_node_ti = ti_now;
    double last_dt_widen = 0.0;

    int no = start_no;

    while(no >= 0) {
        if(no >= tree_slots && no < tree_base) {/* An index between the particle slots and the node base belongs to neither, so the tree is
             * malformed; stop rather than read a side array or Nodes[] out of bounds. */
            endrun(90001024); no = -1; continue;}
        if(no < tree_slots) {
            /* Particle leaf. Only return domain-owned local particles (not a
             * ghost import). cand_out==nullptr on a pure export-discovery walk.
             * Recorded if it may be a neighbour once drifted; the exact test
             * waits for the drift. */
            if(cand_out && no < num_local) {
                const HostWalkShadowParticle *sh =
                    host_walk_shadow_mode_b_leaf(walk_shadow, shadow_n, no, radius_policy);
                const int pass = raw_leaves_only
                    ? mode_b_raw_leaf_shadow_may_pass(no, pos, h_q, type_mask, search_mode,
                                                      radius_policy, j_reach_scale, ti_now,
                                                      &drift_tables, sh, tracks_shadow)
                    : mode_b_leaf_may_pass(no, pos, h_q, type_mask, search_mode,
                                           radius_policy, j_reach_scale, ti_now,
                                           &drift_tables, sh, tracks_shadow);
                if(pass) {cand_out->push_back(no);}
            }
            no = hv ? hv->nextnode[no] : Nextnode[no];
        } else if(no < pseudo_start) {
            /* Internal node. */
            const int off = no - tree_base;
            ModeBHostNode scratch;
            if(const auto *hnp = mode_b_read_node(hv, sparse_soa, off, scratch)) {
                const auto &hn = *hnp;
                if(stop_at_toplevel && (hn.bitflags & (1u << BITFLAG_TOPLEVEL))) return;
                const bool is_top = (hn.bitflags & (1u << BITFLAG_TOPLEVEL)) != 0;
                const int leaf = (export_out && is_top) ? topleaf_map->topleaf_of(no, tree_base) : -1;
#ifdef GHOST_WRITE_DETECTOR
        if(export_out && !is_top && topleaf_map->topleaf_of(no, tree_base) >= 0) {endrun(90001024); return;}
#endif
                if(leaf >= 0 && DomainTask[leaf] == ThisTask) {
                    if(cand_out == nullptr ||
                       (type_mask && TypePresenceMaskTrusted && !(NODE_TYPE_PRESENCE(hn.bitflags) & type_mask))) {
                        no = hn.sibling;
                        continue;
                    }
                } else if((export_out == nullptr || !is_top) &&
                          type_mask && TypePresenceMaskTrusted && !(NODE_TYPE_PRESENCE(hn.bitflags) & type_mask)) {
                    no = hn.sibling;
                    continue;
                }
                double node_len = 0.0, node_h = 0.0;
                mode_b_predict_host_node_bounds(hn, no, ti_now, oneway, type_mask, j_reach_scale,
                                                &last_node_ti, &last_dt_widen, &node_len, &node_h);
                const double R_open = (!oneway && node_h > h_q) ? node_h : h_q;
                int do_open = sphere_aabb_overlap_center_len(pos, hn.center, node_len, R_open);
                if(do_open && leaf >= 0 && DomainTask[leaf] != ThisTask) {
                    if(oneway || source_reach_map_verdict(reach_map_leaf, leaf, no, pos, h_q, type_mask, j_reach_scale) != 0) {
                        export_out->add(DomainTask[leaf], DomainNodeIndex[leaf]);
                    }
                    no = hn.sibling;
                    continue;
                }
                if(do_open) {
                    const int child = hn.nextnode;
                    if(child >= tree_base + MaxNodes && child < pseudo_start) {
                        no = hn.sibling;
                    } else {
                        no = child;
                    }
                } else {
                    no = hn.sibling;
                }
            } else {
                if(sparse_soa) {endrun(90001024); return;}
                struct NODE *nop = &Nodes[no];
                /* Receiver (legacy mode==1): re-entering the top-level tree means
                 * the exported branch is done. */
                if(stop_at_toplevel && (nop->u.d.bitflags & (1 << BITFLAG_TOPLEVEL))) return;
                const bool is_top = (nop->u.d.bitflags & (1 << BITFLAG_TOPLEVEL)) != 0;
                const int leaf = (export_out && is_top) ? topleaf_map->topleaf_of(no, tree_base) : -1;
#ifdef GHOST_WRITE_DETECTOR
        if(export_out && !is_top && topleaf_map->topleaf_of(no, tree_base) >= 0) {endrun(90001024); return;}
#endif
                if(leaf >= 0 && DomainTask[leaf] == ThisTask) {
                    if(cand_out == nullptr ||
                       (type_mask && TypePresenceMaskTrusted && !(NODE_TYPE_PRESENCE(nop->u.d.bitflags) & type_mask))) {
                        no = nop->u.d.sibling;
                        continue;
                    }
                } else if((export_out == nullptr || !is_top) &&
                          type_mask && TypePresenceMaskTrusted && !(NODE_TYPE_PRESENCE(nop->u.d.bitflags) & type_mask)) {
                    no = nop->u.d.sibling;
                    continue;
                }
                /* Read-only prediction of box length and (for SYMMETRIC) per-type bands at ti_now. */
                double node_len = 0.0, node_h = 0.0;
                mode_b_predict_node_bounds(no, ti_now, oneway, type_mask, j_reach_scale,
                                           &last_node_ti, &last_dt_widen, &node_len, &node_h);
                /* Single open predicate for traversal AND export: the per-type band
                 * for SYMMETRIC (dominant + cross-rank-fresh -> bounds every loop's
                 * remote reach), h_q for ONEWAY.  No scalar/per-type dual path. */
                const double R_open = (!oneway && node_h > h_q) ? node_h : h_q;
                int do_open = sphere_aabb_overlap_len(pos, nop, node_len, R_open);
                if(do_open && leaf >= 0 && DomainTask[leaf] != ThisTask) {
                    /* the node bound opened it; the source-reach map may show no member can pair with this query */
                    if(oneway || source_reach_map_verdict(reach_map_leaf, leaf, no, pos, h_q, type_mask, j_reach_scale) != 0) {
                        export_out->add(DomainTask[leaf], DomainNodeIndex[leaf]);
                    }
                    no = nop->u.d.sibling;
                    continue;
                }
                if(do_open) {
                    const int child = nop->u.d.nextnode;
                    if(child >= tree_base + MaxNodes && child < pseudo_start) {
                        no = nop->u.d.sibling;
                    } else {
                        no = child;
                    }
                } else {
                    no = nop->u.d.sibling;
                }
            }
        } else {
            /* Pseudo-particle node (cross-rank subtree root; reached only for
             * remote topleaves the LET did not ship/redirect — with the
             * topleaf-boundary export above this branch is normally never hit,
             * but it keeps non-LET / unshipped-leaf / malformed-topleaf-map
             * configs correct). Gate the export on the open predicate against the
             * topleaf node's own geometry (per-type reach for SYMMETRIC), then
             * skip forward exactly as the legacy
             * force walkers: the pseudo index is shifted by the local-node +
             * foreign-node reservation (Phase-9 layout). */
            if(export_out) {
                const int leaf = no - pseudo_start;
                if(leaf >= 0 && leaf < NTopleaves && DomainTask[leaf] != ThisTask) {
                    int do_export = 1;
                    if(!oneway) {   /* re-test at the topleaf's OWN box + per-type reach */
                        const int tl_node = DomainNodeIndex[leaf];
                        if(tl_node >= tree_base && tl_node < pseudo_start) {
                            double tl_len = 0.0, node_h = 0.0;
                            const int tl_off = tl_node - tree_base;
                            ModeBHostNode scratch;
                            if(const auto *tl = mode_b_read_node(hv, sparse_soa, tl_off, scratch)) {
                                const auto &tl_hn = *tl;
                                mode_b_predict_host_node_bounds(tl_hn, tl_node, ti_now, /*oneway=*/0, type_mask, j_reach_scale,
                                                                &last_node_ti, &last_dt_widen, &tl_len, &node_h);
                                const double R_exp_tl = (node_h > h_q) ? node_h : h_q;
                                do_export = sphere_aabb_overlap_center_len(pos, tl_hn.center, tl_len, R_exp_tl);
                            } else {
                                mode_b_predict_node_bounds(tl_node, ti_now, /*oneway=*/0, type_mask, j_reach_scale,
                                                           &last_node_ti, &last_dt_widen, &tl_len, &node_h);
                                const double R_exp_tl = (node_h > h_q) ? node_h : h_q;
                                do_export = sphere_aabb_overlap_len(pos, &Nodes[tl_node], tl_len, R_exp_tl);
                            }
                            if(do_export && source_reach_map_verdict(reach_map_leaf, leaf, tl_node, pos, h_q, type_mask, j_reach_scale) == 0) {do_export = 0;}
                        }
                    }
                    if(do_export) export_out->add(DomainTask[leaf], DomainNodeIndex[leaf]);
                }
            }
            const int pseudo_ord = no - pseudo_start;
            no = (hv && pseudo_ord >= 0 && pseudo_ord < hv->ntopleaves)
                     ? hv->nextnode[tree_slots + pseudo_ord]
                     : Nextnode[tree_slots + pseudo_ord];
        }
    }
}

/* LOCAL-candidates walk (legacy-mode==0 without export): from root, collect
 * local matches, skip pseudo-nodes. Behavior byte-identical to the prior broadcast-only
 * walker (export_out=nullptr, stop_at_toplevel=false). */
void mode_b_local_neighbor_walk(const double pos[3],
                                double h_q,
                                unsigned int type_mask,
                                int search_mode,
                                mode_b_radius_policy_t radius_policy,
                                std::vector<int>& out,
                                double j_reach_scale)
{
    mode_b_walk_impl(pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale,
                     /*start_no=*/All.TreeNodeIndexBase, /*stop_at_toplevel=*/false,
                     &out, /*topleaf_map=*/nullptr, /*export_out=*/nullptr);
}

void mode_b_local_neighbor_walk_raw(const double pos[3], double h_q,
                                    unsigned int type_mask, int search_mode,
                                    mode_b_radius_policy_t radius_policy,
                                    std::vector<int>& out, double j_reach_scale)
{
    mode_b_walk_impl(pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale,
                     All.TreeNodeIndexBase, false, &out, nullptr, nullptr, true);
}

/* SENDER walk: from root, record targeted exports at reached remote topleaves
 * / pseudo-nodes; optionally ALSO collect local candidates in the same
 * traversal (cand_out != nullptr = the FUSED legacy-mode==0 walk: one
 * traversal, two sinks, each gated by its own predicate — see the
 * ModeBWalkReach table). Export decisions always use the cross-rank scalar
 * hmax reach so targeting covers remote h_j. */
void mode_b_walk_and_export(const double pos[3],
                            double h_q,
                            unsigned int type_mask,
                            int search_mode,
                            mode_b_radius_policy_t radius_policy,
                            std::vector<int>* cand_out,
                            const ModeBTopleafMap& topleaf_map,
                            ModeBExportSink& sink,
                            double j_reach_scale)
{
    mode_b_walk_impl(pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale,
                     /*start_no=*/All.TreeNodeIndexBase, /*stop_at_toplevel=*/false,
                     cand_out, &topleaf_map, &sink);
}

void mode_b_walk_and_export_raw(const double pos[3],
                                double h_q,
                                unsigned int type_mask,
                                int search_mode,
                                mode_b_radius_policy_t radius_policy,
                                std::vector<int>* cand_out,
                                const ModeBTopleafMap& topleaf_map,
                                ModeBExportSink& sink,
                                double j_reach_scale)
{
    mode_b_walk_impl(pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale,
                     All.TreeNodeIndexBase, false, cand_out, &topleaf_map, &sink, true);
}

/* Narrow ONEWAY top-tree walk collecting remote top-leaf indices overlapping (pos, h_q).
 * Never descends into local topleaves and never uses symmetric node_h bands. */
static void mode_b_walk_oneway_remote_leaves(const double pos[3],
                                             double h_q,
                                             const ModeBTopleafMap &topleaf_map,
                                             std::vector<int> &out_leaves)
{
    const int tree_base    = All.TreeNodeIndexBase;
    const int tree_slots   = All.TreeParticleSlots;
    const int pseudo_start = tree_base + MaxNodes + MaxForeignNodes;
    const integertime ti_now = All.Ti_Current;
    const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready();
    const bool sparse_soa = !hv && gpu_gravity_tree_host_aos_stale();
    integertime last_node_ti = ti_now;
    double last_dt_widen = 0.0;
    int no = tree_base;

    while(no >= 0) {
        if(no >= tree_slots && no < tree_base) {
            endrun(90001024);
            return;
        }
        if(no < tree_slots) {
            no = hv ? hv->nextnode[no] : Nextnode[no];
        } else if(no < pseudo_start) {
            const int off = no - tree_base;
            ModeBHostNode scratch;
            if(const auto *hnp = mode_b_read_node(hv, sparse_soa, off, scratch)) {
                const auto &hn = *hnp;
                double node_len = 0.0, node_h = 0.0;
                mode_b_predict_host_node_bounds(hn, no, ti_now, /*oneway=*/1, 0u, 1.0,
                                                &last_node_ti, &last_dt_widen, &node_len, &node_h);
                if(sphere_aabb_overlap_center_len(pos, hn.center, node_len, h_q)) {
                    const int leaf = topleaf_map.topleaf_of(no, tree_base);
                    if(leaf >= 0) {
                        if(DomainTask[leaf] != ThisTask) {out_leaves.push_back(leaf);}
                        no = hn.sibling;
                        continue;
                    }
                    const int child = hn.nextnode;
                    no = (child >= tree_base + MaxNodes && child < pseudo_start) ? hn.sibling : child;
                } else {
                    no = hn.sibling;
                }
            } else {
                if(sparse_soa) {endrun(90001024); return;}
                struct NODE *nop = &Nodes[no];
                double node_len = 0.0, node_h = 0.0;
                mode_b_predict_node_bounds(no, ti_now, /*oneway=*/1, 0u, 1.0,
                                           &last_node_ti, &last_dt_widen, &node_len, &node_h);
                if(sphere_aabb_overlap_len(pos, nop, node_len, h_q)) {
                    const int leaf = topleaf_map.topleaf_of(no, tree_base);
                    if(leaf >= 0) {
                        if(DomainTask[leaf] != ThisTask) {out_leaves.push_back(leaf);}
                        no = nop->u.d.sibling;
                        continue;
                    }
                    const int child = nop->u.d.nextnode;
                    no = (child >= tree_base + MaxNodes && child < pseudo_start) ? nop->u.d.sibling : child;
                } else {
                    no = nop->u.d.sibling;
                }
            }
        } else {
            const int leaf = no - pseudo_start;
            if(leaf >= 0 && leaf < NTopleaves && DomainTask[leaf] != ThisTask) {
                out_leaves.push_back(leaf);
            }
            const int pseudo_ord = no - pseudo_start;
            no = (hv && pseudo_ord >= 0 && pseudo_ord < hv->ntopleaves)
                     ? hv->nextnode[tree_slots + pseudo_ord]
                     : Nextnode[tree_slots + pseudo_ord];
        }
    }
}

void mode_b_walk_and_export_split(const double pos[3],
                                  double h_q,
                                  unsigned int type_mask,
                                  int search_mode,
                                  mode_b_radius_policy_t radius_policy,
                                  const ModeBTopleafMap& topleaf_map,
                                  const SourceReachSplitPrep& split_prep,
                                  std::vector<int>& leaf_scratch,
                                  ModeBExportSink& sink,
                                  double j_reach_scale)
{
    if(!split_prep.valid || search_mode == MODE_B_SEARCH_ONEWAY || topleaf_map.topnode_map_size <= 0 ||
       (gpu_gravity_tree_host_aos_stale() && !mode_b_host_tree_view_if_ready()) ||
       All.TreeNodeIndexBase <= 0 || Nodes == NULL || Nextnode == NULL)
    {
        mode_b_walk_and_export(pos, h_q, type_mask, search_mode, radius_policy,
                               /*cand_out=*/nullptr, topleaf_map, sink, j_reach_scale);
        return;
    }
    const int reach_map_leaf = source_reach_map_query_leaf(pos);
    const long long own_recv_n = (reach_map_leaf >= 0) ? source_reach_map_own_recv_count(reach_map_leaf) : 0;
    const bool has_fb_hier = !split_prep.fb_l2.empty();
    const bool too_much_linear = has_fb_hier
        ? (own_recv_n > SOURCE_REACH_SPLIT_MAX_LINEAR_WORK)
        : (own_recv_n + (long long) split_prep.fallback_leaves.size() > SOURCE_REACH_SPLIT_MAX_LINEAR_WORK);
    if(reach_map_leaf < 0 || too_much_linear)
    {
        mode_b_walk_and_export(pos, h_q, type_mask, search_mode, radius_policy,
                               /*cand_out=*/nullptr, topleaf_map, sink, j_reach_scale);
        return;
    }
    leaf_scratch.clear();
    mode_b_walk_oneway_remote_leaves(pos, h_q, topleaf_map, leaf_scratch);
    if(own_recv_n > 0 || !split_prep.fallback_leaves.empty()) {
        source_reach_map_collect_j_side(split_prep, reach_map_leaf, pos, leaf_scratch);
    }
    if(leaf_scratch.size() > 1)
    {
        std::sort(leaf_scratch.begin(), leaf_scratch.end());
        leaf_scratch.erase(std::unique(leaf_scratch.begin(), leaf_scratch.end()), leaf_scratch.end());
    }
    for(int leaf : leaf_scratch)
    {
        sink.add(DomainTask[leaf], DomainNodeIndex[leaf]);
    }
}

int mode_b_build_remote_top_filter(int search_mode, unsigned int supply_mask, double j_reach_scale,
                                   std::vector<struct GxTopFilterNode> &out, double *srm_root_half_out)
{
    out.clear();
    if(srm_root_half_out) {*srm_root_half_out = 0.0;}
#if defined(BOX_SHEARING) || defined(SHEARING_BOX)
    (void)search_mode; (void)supply_mask; (void)j_reach_scale;
    return -1;
#else
    if(NTask <= 1 || All.TreeNodeIndexBase <= 0 || Nodes == NULL || Nextnode == NULL) {return -1;}
    const ModeBTopleafMap *topleaf_map_ptr = nullptr;
    try { topleaf_map_ptr = &mode_b_topleaf_map_current(); }
    catch(const std::bad_alloc &) { return -1; }
    const ModeBTopleafMap &topleaf_map = *topleaf_map_ptr;
    if(topleaf_map.topnode_map_size <= 0) {return -1;}
    const int tree_base    = All.TreeNodeIndexBase;
    const int tree_slots   = All.TreeParticleSlots;
    const int foreign_start = tree_base + MaxNodes;
    const int pseudo_start = foreign_start + MaxForeignNodes;
    const integertime ti_now = All.Ti_Current;
    const int oneway = (search_mode == MODE_B_SEARCH_ONEWAY) ? 1 : 0;
    const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready();
    if(!hv && (gpu_tree_node_arrays_on_device() || gpu_gravity_tree_host_aos_stale())) {return -1;}
    const SourceReachSplitPrep *srm_prep = nullptr;
    if(!oneway && srm_root_half_out) {source_reach_map_prepare();}
    const double srm_root_half = (!oneway && srm_root_half_out && source_reach_map_tests_members())
        ? source_reach_map_root_build_half_len() : 0.0;
    if(srm_root_half > 0.0) {
        const SourceReachSplitPrep &prep = source_reach_map_get_split_prep(supply_mask, j_reach_scale);
        if(prep.valid && prep.remote.size() >= (size_t)NTopleaves) {srm_prep = &prep;}
    }
    integertime last_node_ti = ti_now;
    double last_dt_widen = 0.0;
    static constexpr int MAX_FILTER_NODES = 16384;
    static constexpr int MAX_DEPTH = 64;
    bool aborted = false;

    auto node_props = [&](int no, double center[3], double *len_out, double *h_out, int *child_out, int *sib_out) -> bool {
        const int off = no - tree_base;
        if(hv) {
            if(off < 0 || off >= hv->num_nodes) {return false;}
            const ModeBHostNode &hn = hv->nodes[off];
            double nlen = 0.0, nh = 0.0;
            mode_b_predict_host_node_bounds(hn, no, ti_now, oneway, supply_mask, j_reach_scale,
                                            &last_node_ti, &last_dt_widen, &nlen, &nh);
            center[0] = hn.center[0]; center[1] = hn.center[1]; center[2] = hn.center[2];
            *len_out = nlen;
            *h_out = oneway ? 0.0 : nh;
            *child_out = hn.nextnode;
            *sib_out = hn.sibling;
            return true;
        }
        if(gpu_gravity_tree_host_aos_stale() || no < tree_base || no >= foreign_start) {return false;}
        struct NODE *nop = &Nodes[no];
        double nlen = 0.0, nh = 0.0;
        mode_b_predict_node_bounds(no, ti_now, oneway, supply_mask, j_reach_scale,
                                   &last_node_ti, &last_dt_widen, &nlen, &nh);
        center[0] = (double)nop->center[0]; center[1] = (double)nop->center[1]; center[2] = (double)nop->center[2];
        *len_out = nlen;
        *h_out = oneway ? 0.0 : nh;
        *child_out = nop->u.d.nextnode;
        *sib_out = nop->u.d.sibling;
        return true;
    };

    /* Pre-order DFS returning true iff subtree rooted at `no` contains a remote or SRM receiver leaf. */
    auto build_rec = [&](auto &&self, int no, int depth) -> bool {
        if(aborted || depth > MAX_DEPTH || (int)out.size() >= MAX_FILTER_NODES) {aborted = true; return false;}
        double center[3] = {0, 0, 0}, nlen = 0.0, nh = 0.0;
        int child = -1, sib = -1;
        if(!node_props(no, center, &nlen, &nh, &child, &sib)) {aborted = true; return false;}
        const int leaf = topleaf_map.topleaf_of(no, tree_base);
        if(leaf >= 0) {
            const bool owned = (DomainTask[leaf] == ThisTask);
            if(owned && !srm_prep) {return false;}
            struct GxTopFilterNode fn;
            fn.center[0] = center[0]; fn.center[1] = center[1]; fn.center[2] = center[2];
            fn.len = nlen; fn.sym_h = nh;
            fn.nextnode = -1; fn.sibling = -1; fn.is_remote = 1;
            if(srm_prep) {
                if(owned) {
                    fn.sym_h = 0.0;
                    if(!source_reach_map_own_leaf_has_active_recv(leaf, *srm_prep)) {
                        const double half = source_reach_map_own_leaf_filter_half_len(leaf, center);
                        if(!(half > 0.0)) {return false;} // Uncertified queries pass through on the device.
                        fn.len = 2.0 * half;
                        fn.is_remote = -1; // Owned build cube with no matching non-fallback records.
                    }
                } else {
                    const SourceReachRemoteLeafPrep &rp = srm_prep->remote[(size_t)leaf];
                    fn.sym_h = rp.fallback ? DMAX(nh, rp.node_h) : 0.0;
                    if(rp.fallback) {
                        for(int ax = 0; ax < 3; ax++) {
                            fn.len = DMAX(fn.len, 2.0 * (fabs(rp.center[ax] - center[ax]) + rp.half_len));
                        }
                    }
                }
            }
            out.push_back(fn);
            return true;
        }
        const size_t my_idx = out.size();
        struct GxTopFilterNode fn;
        fn.center[0] = center[0]; fn.center[1] = center[1]; fn.center[2] = center[2];
        fn.len = nlen; fn.sym_h = nh;
        fn.nextnode = -1; fn.sibling = -1; fn.is_remote = 0;
        out.push_back(fn);

        bool any_remote = false;
        bool conservative_remote = false;
        double max_child_sym_h = 0.0;
        int c = child;
        int guard = 0;
        while(c >= 0 && c != sib) {
            if(++guard > 262144) {aborted = true; return false;}
            if(c < tree_slots) {
                if(hv) {
                    if(c >= hv->particle_links) {aborted = true; return false;}
                    c = hv->nextnode[c];
                } else {
                    c = Nextnode[c];
                }
            } else if(c < tree_base) {
                aborted = true; return false;
            } else if(c < foreign_start) {
                int c_child = -1, c_sib = -1;
                double dummy_c[3], dummy_l = 0, dummy_h = 0;
                if(!node_props(c, dummy_c, &dummy_l, &dummy_h, &c_child, &c_sib)) {aborted = true; return false;}
                const size_t child_idx = out.size();
                if(self(self, c, depth + 1)) {
                    any_remote = true;
                    if(srm_prep) {
                        const GxTopFilterNode &ch = out[child_idx];
                        max_child_sym_h = DMAX(max_child_sym_h, ch.sym_h);
                        for(int ax = 0; ax < 3; ax++) {
                            const double need_len = 2.0 * (fabs(ch.center[ax] - center[ax]) + 0.5 * ch.len);
                            out[my_idx].len = DMAX(out[my_idx].len, need_len);
                        }
                    }
                }
                if(aborted) {return false;}
                c = c_sib;
            } else if(c < pseudo_start) {
                /* Foreign node inside top-level subtree: conservatively mark parent remote. */
                conservative_remote = true;
                break;
            } else {
                const int pleaf = c - pseudo_start;
                if(pleaf >= 0 && pleaf < NTopleaves && DomainTask[pleaf] != ThisTask) {
                    conservative_remote = true;
                    break;
                }
                if(hv) {
                    if(pleaf < 0 || pleaf >= hv->ntopleaves) {aborted = true; return false;}
                    c = hv->nextnode[hv->tree_slots + pleaf];
                } else {
                    if(pleaf < 0 || pleaf >= NTopleaves) {aborted = true; return false;}
                    c = Nextnode[tree_slots + pleaf];
                }
            }
        }
        if(conservative_remote) {
            if(srm_prep) {aborted = true; return false;}
            out.resize(my_idx + 1);
            out[my_idx].is_remote = 1;
            out[my_idx].nextnode = -1;
            return true;
        }
        if(!any_remote) {
            out.resize(my_idx);
            return false;
        }
        if(srm_prep) {out[my_idx].sym_h = max_child_sym_h;}
        out[my_idx].nextnode = (int)(my_idx + 1);
        out[my_idx].sibling = (int)out.size();
        return true;
    };

    try {
        out.reserve((size_t)((NTopleaves > 0 && NTopleaves < 4096) ? (NTopleaves * 2) : 1024));
        (void)build_rec(build_rec, tree_base, 0);
    } catch(const std::bad_alloc &) {
        aborted = true;
    }
    if(aborted || out.empty()) {
        out.clear();
        if(srm_prep) {return mode_b_build_remote_top_filter(search_mode, supply_mask, j_reach_scale, out);}
        return -1;
    }
    if(srm_prep) {*srm_root_half_out = srm_root_half;}
    /* In pre-order DFS flattening, a leaf's next node is i + 1 (or -1 at end), and an internal
     * node's sibling was stamped with its subtree end index (convert == n to -1). */
    const int n = (int)out.size();
    for(int i = 0; i < n; i++) {
        if(out[(size_t)i].nextnode < 0) {
            out[(size_t)i].sibling = (i + 1 < n) ? (i + 1) : -1;
        } else if(out[(size_t)i].sibling >= n) {
            out[(size_t)i].sibling = -1;
        }
    }
    return n;
#endif
}

/* RECEIVER walk: resume from each exported start-node (open its children like
 * legacy density.cc:272), stop at the top-level boundary. Multiple entries
 * (legacy NodeList) cover disjoint exported subtrees. */
void mode_b_walk_from_start_nodes(const double pos[3],
                                  double h_q,
                                  unsigned int type_mask,
                                  int search_mode,
                                  mode_b_radius_policy_t radius_policy,
                                  const int *node_list,
                                  int n_nodes,
                                  std::vector<int>& out,
                                  double j_reach_scale)
{
    if(All.TreeNodeIndexBase <= 0 || Nodes == NULL || Nextnode == NULL) return;
    const int tree_base      = All.TreeNodeIndexBase;
    const int foreign_start = tree_base + MaxNodes;
    const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready();
    const bool sparse_soa = !hv && gpu_gravity_tree_host_aos_stale();
    for(int k = 0; k < n_nodes; k++) {
        const int nl = node_list[k];
        if(nl < 0) break;   /* -1 terminator (legacy NodeList convention) */
        /* Defensive: a start-node arrives over MPI; it is a top leaf this rank owns, so it must be a
         * node of the LOCAL tree.  Skip a corrupt entry rather than walk imported nodes or read past
         * their storage. */
        if(nl < tree_base || nl >= foreign_start) continue;
        const int nl_off = nl - tree_base;
        if(nl_off >= Numnodestree) {continue;}
        ModeBHostNode scratch{};
        const ModeBHostNode *hnp = mode_b_read_node(hv, sparse_soa, nl_off, scratch);
        if(!hnp && sparse_soa) {continue;}
        const int start = hnp ? hnp->nextnode : Nodes[nl].u.d.nextnode;
        mode_b_walk_impl(pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale,
                         start, /*stop_at_toplevel=*/true,
                         &out, /*topleaf_map=*/nullptr, /*export_out=*/nullptr);
    }
}

void mode_b_walk_from_start_nodes_raw(const double pos[3],
                                      double h_q,
                                      unsigned int type_mask,
                                      int search_mode,
                                      mode_b_radius_policy_t radius_policy,
                                      const int *node_list,
                                      int n_nodes,
                                      std::vector<int>& out,
                                      double j_reach_scale, ModeBRawShadowPolicy shadow_policy,
                                      int prefix_nodes, size_t *prefix_length)
{
    if(prefix_length) {*prefix_length = size_t(-1);}
    if(prefix_length && (prefix_nodes < 0 || prefix_nodes > n_nodes)) {return;}
    if(prefix_length && n_nodes == 0) {*prefix_length = 0; return;}
    if(All.TreeNodeIndexBase <= 0 || Nodes == NULL || Nextnode == NULL) return;
    const size_t row_begin = out.size();
    size_t prefix_count = 0;
    bool complete = true;
    const int tree_base = All.TreeNodeIndexBase;
    const int foreign_start = tree_base + MaxNodes;
    const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready();
    const bool sparse_soa = !hv && gpu_gravity_tree_host_aos_stale();
    for(int k = 0; k < n_nodes; k++) {
        const int nl = node_list[k];
        if(nl < 0) {complete = false; break;}
        if(nl < tree_base || nl >= foreign_start) {complete = false; continue;}
        const int nl_off = nl - tree_base;
        if(nl_off >= Numnodestree) {complete = false; continue;}
        ModeBHostNode scratch{};
        const ModeBHostNode *hnp = mode_b_read_node(hv, sparse_soa, nl_off, scratch);
        if(!hnp && sparse_soa) {complete = false; continue;}
        const int start = hnp ? hnp->nextnode : Nodes[nl].u.d.nextnode;
        mode_b_walk_impl(pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale,
                         start, true, &out, nullptr, nullptr, true, shadow_policy);
        if(prefix_length && k + 1 == prefix_nodes) {prefix_count = out.size() - row_begin;}
    }
    if(prefix_length && complete) {*prefix_length = prefix_count;}
}

const ModeBHostNode *mode_b_top_tree_ensure(int *n_top_out)
{
    if(n_top_out) { *n_top_out = 0; }
    if(!force_tree_is_allocated() || All.TreeNodeIndexBase <= 0 || NTopnodes <= 0 || NTopnodes > Numnodestree) {
        return nullptr;
    }
    /* Reuse the already-materialized host tree view when available (zero D2H / zero fences). */
    if(const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready()) {
        if(hv->num_nodes >= NTopnodes) {
            if(n_top_out) { *n_top_out = NTopnodes; }
            return hv->nodes;
        }
    }
    /* S10-v3: bound_epoch bumps every step on active hmax/motion updates. Packing large top
     * trees (e.g. CAAR 139k nodes = 15.6 MiB / 3 PCIe chunks) into host memory every step
     * costs ~12 s and +3.3k fences; cap host top-tree packing to small trees so large raw_ipc
     * runs stay 100% in HBM via mode_b_gpu_oneway_export_walk_device (0 lazy mats). */
    static constexpr int kModeBTopTreePackMaxNodes = 4096;
    if(NTopnodes > kModeBTopTreePackMaxNodes) {
        return nullptr;
    }
    const long gen = force_treebuild_generation();
    const uint64_t epoch_now = __atomic_load_n(&g_host_tree.bound_epoch, __ATOMIC_ACQUIRE);
    if(g_top_tree.valid && g_top_tree.generation == gen && g_top_tree.bound_epoch == epoch_now &&
       g_top_tree.tree_base == All.TreeNodeIndexBase && g_top_tree.n_top == NTopnodes &&
       (int)g_top_tree.nodes.size() >= NTopnodes) {
        if(n_top_out) { *n_top_out = g_top_tree.n_top; }
        return g_top_tree.nodes.data();
    }
    if(!gpu_gravity_tree_slabs_are_raw_ipc()) { return nullptr; }
#ifdef _OPENMP
    if(omp_in_parallel()) { return nullptr; }
#endif
    /* P1-2: Drain any in-flight async top-bounds kernel BEFORE reading epoch & packing
     * so we never cache pre-update bounds under a post-update bound_epoch. */
    gpu_top_bounds_drain_async();
    const long gen_before = force_treebuild_generation();
    const uint64_t epoch_before = __atomic_load_n(&g_host_tree.bound_epoch, __ATOMIC_ACQUIRE);
    const int n_top = NTopnodes;
    const int tbase = All.TreeNodeIndexBase;
    if(n_top <= 0 || n_top > Numnodestree || tbase <= 0) { return nullptr; }
    g_top_tree.valid = 0;
    try {
        if((int)g_top_tree.nodes.size() < n_top) { g_top_tree.nodes.resize((size_t)n_top); }
    } catch(...) {
        return nullptr;
    }
    if(gpu_mode_b_pack_top_nodes(g_top_tree.nodes.data(), n_top) != 0) { return nullptr; }
    const uint64_t epoch_after = __atomic_load_n(&g_host_tree.bound_epoch, __ATOMIC_ACQUIRE);
    if(epoch_after != epoch_before || force_treebuild_generation() != gen_before) {
        return nullptr;
    }
    g_top_tree.generation  = gen_before;
    g_top_tree.bound_epoch = epoch_before;
    g_top_tree.tree_base   = tbase;
    g_top_tree.n_top       = n_top;
    g_top_tree.valid       = 1;
    if(n_top_out) { *n_top_out = n_top; }
    return g_top_tree.nodes.data();
}

int mode_b_host_oneway_export_walk_top_tree(const ModeBDeviceQuery *queries_host,
                                            int n_queries,
                                            const ModeBTopleafMap &topleaf_map,
                                            std::vector<int>& out_off,
                                            std::vector<int>& out_leaves)
{
    out_off.clear();
    out_leaves.clear();
    if(!queries_host || n_queries <= 0 || NTask <= 1 || !force_tree_is_allocated() ||
       All.TreeNodeIndexBase <= 0 || NTopnodes <= 0 || NTopnodes > Numnodestree ||
       !DomainTask || !DomainNodeIndex) {
        return 0;
    }
    const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready();
    const ModeBHostNode *top_nodes = nullptr;
    int n_top = 0;
    if(hv && hv->num_nodes >= NTopnodes) {
        top_nodes = hv->nodes;
        n_top = NTopnodes;
    } else if(gpu_gravity_tree_slabs_are_raw_ipc()) {
        top_nodes = mode_b_top_tree_ensure(&n_top);
    } else {
        return 0;
    }
    if(!top_nodes || n_top <= 0) { return 0; }

    const int tree_base = All.TreeNodeIndexBase;
    const int foreign_base = tree_base + MaxNodes;
    const int pseudo_start = tree_base + MaxNodes + MaxForeignNodes;
    const int this_task = ThisTask;
    const integertime ti_now = All.Ti_Current;
    integertime last_ti = ti_now;
    double last_dt_widen = 0.0;

    out_off.resize((size_t)n_queries + 1u);
    out_off[0] = 0;
    for(int mi = 0; mi < n_queries; ++mi) {
        const ModeBDeviceQuery &q = queries_host[mi];
        const double h_q = q.h_search;
        if(h_q > 0.0) {
            int no = tree_base;
            while(no >= 0) {
                const int off = no - tree_base;
                /* Intentional decline on non-top-node indices (e.g. pseudo-particles/particle slots);
                 * caller falls back to mode_b_gpu_oneway_export_walk_device which handles them. */
                if(off < 0 || off >= n_top) {
                    out_off.clear(); out_leaves.clear();
                    return 0;
                }
                const ModeBHostNode &hn = top_nodes[off];
                const int leaf = topleaf_map.topleaf_of(no, tree_base);
                if(leaf >= 0) {
                    if(leaf >= NTopleaves) {
                        out_off.clear(); out_leaves.clear();
                        return 0;
                    }
                    if(DomainTask[leaf] == this_task) {
                        no = hn.sibling;
                        continue;
                    }
                } else {
                    if(!(hn.bitflags & (1u << BITFLAG_INTERNAL_TOPLEVEL))) {
                        out_off.clear(); out_leaves.clear();
                        return 0;
                    }
                }
                double node_len = 0.0, node_h = 0.0;
                mode_b_predict_host_node_bounds(hn, no, ti_now, /*oneway=*/1, 0u, 1.0,
                                                &last_ti, &last_dt_widen, &node_len, &node_h);
                const int do_open = sphere_aabb_overlap_center_len(q.pos, hn.center, node_len, h_q);
                if(leaf >= 0) {
                    if(do_open) { out_leaves.push_back(leaf); }
                    no = hn.sibling;
                    continue;
                }
                if(do_open) {
                    const int child = hn.nextnode;
                    no = (child >= foreign_base && child < pseudo_start) ? hn.sibling : child;
                } else {
                    no = hn.sibling;
                }
            }
        }
        out_off[(size_t)mi + 1u] = (int)out_leaves.size();
    }
    return 1;
}

int mode_b_oneway_node_overlaps_query(const double pos[3], double h_q, int node_no)
{
    if(h_q <= 0.0) return 0;
    if(All.TreeNodeIndexBase <= 0 || Nodes == NULL) return 1;
    const int tree_base = All.TreeNodeIndexBase;
    if(node_no < tree_base || node_no >= tree_base + MaxNodes) return 1;
    const integertime ti_now = All.Ti_Current;
    integertime last_ti = ti_now;
    double last_dt_widen = 0.0;
    double node_len = 0.0, node_h = 0.0;
    const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready();
    const int off = node_no - tree_base;
    if(!hv && gpu_gravity_tree_slabs_are_raw_ipc()) {
        int n_top = 0;
        const ModeBHostNode *top_nodes = (off >= 0 && off < NTopnodes) ? mode_b_top_tree_ensure(&n_top) : nullptr;
        if(top_nodes && off < n_top) {
            const auto &hn = top_nodes[off];
#ifdef GHOST_WRITE_DETECTOR
            ModeBHostNode live_chk{};
            if(gpu_gravity_tree_read_mode_b_node_dev(&live_chk, off) == 0) {
                if(hn.len < live_chk.len || hn.vmax < live_chk.vmax) {
                    endrun(90001025);
                }
            }
#endif
            mode_b_predict_host_node_bounds(hn, node_no, ti_now, /*oneway=*/1, 0u, 1.0,
                                            &last_ti, &last_dt_widen, &node_len, &node_h);
            return sphere_aabb_overlap_center_len(pos, hn.center, node_len, h_q);
        }
        /* P1-4: Never silently trigger full host-tree pack from inside pruning loop;
         * returning 1 is strictly conservative (keeps node in export/current set). */
        return 1;
    }
    const bool sparse_soa = !hv && gpu_gravity_tree_host_aos_stale();
    ModeBHostNode scratch;
    if(const auto *hnp = mode_b_read_node(hv, sparse_soa, off, scratch)) {
        const auto &hn = *hnp;
        mode_b_predict_host_node_bounds(hn, node_no, ti_now, /*oneway=*/1, 0u, 1.0,
                                        &last_ti, &last_dt_widen, &node_len, &node_h);
        return sphere_aabb_overlap_center_len(pos, hn.center, node_len, h_q);
    }
    if(sparse_soa) {return 1;}
    mode_b_predict_node_bounds(node_no, ti_now, /*oneway=*/1, 0u, 1.0,
                               &last_ti, &last_dt_widen, &node_len, &node_h);
    return sphere_aabb_overlap_len(pos, &Nodes[node_no], node_len, h_q);
}

/* Read-only post-drift candidate filter: keeps exactly those candidates satisfying
 * (pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale) in walk order. */
size_t mode_b_filter_candidates_post_drift_slice(const double pos[3],
                                                 double h_q,
                                                 unsigned int type_mask,
                                                 int search_mode,
                                                 mode_b_radius_policy_t radius_policy,
                                                 double j_reach_scale,
                                                 int *cands,
                                                 size_t n)
{
    if(n == 0 || !cands) return 0;
    int shadow_n = 0;
    const auto *walk_shadow = host_walk_shadow_geometry_ptr(&shadow_n);
    const bool tracks_shadow = gx_motion_target_tracks_shadow();
    const integertime ti_now = All.Ti_Current;
#ifdef _OPENMP
    if(!omp_in_parallel() && n >= 8192 &&
       gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n)) {
        try {
            const int nthr = std::max(1, gizmo_host_thread_count());
            std::vector<std::vector<int>> per_t((size_t)nthr);
            int oom = 0;
            int used_threads = 0;
#pragma omp parallel num_threads(nthr)
            {
                const int tid = omp_get_thread_num();
                const int actual_nthr = omp_get_num_threads();
#pragma omp single
                used_threads = actual_nthr;
                const size_t lo = (n * (size_t)tid) / (size_t)actual_nthr;
                const size_t hi = (n * (size_t)(tid + 1)) / (size_t)actual_nthr;
                std::vector<int> mine;
                try {
                    mine.reserve((hi - lo) / 4 + 16);
                    for(size_t k = lo; k < hi; k++) {
                        const int j = cands[k];
                        const auto *leaf = host_walk_shadow_mode_b_leaf(walk_shadow, shadow_n, j, radius_policy);
                        if(particle_passes(j, pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale,
                                           leaf && leaf->Ti_current == ti_now ? leaf : nullptr, tracks_shadow)) {
                            mine.push_back(j);
                        }
                    }
                } catch(const std::bad_alloc &) {
                    __atomic_store_n(&oom, 1, __ATOMIC_RELAXED);
                }
                per_t[(size_t)tid].swap(mine);
            }
            if(!oom) {
                std::vector<size_t> off((size_t)used_threads + 1, 0);
                for(int t = 0; t < used_threads; t++) {off[(size_t)t + 1] = off[(size_t)t] + per_t[(size_t)t].size();}
                const size_t n_kept = off[(size_t)used_threads];
                if(n_kept > 0) {
#pragma omp parallel for schedule(static) num_threads(used_threads) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n_kept))
                    for(int t = 0; t < used_threads; t++) {
                        const std::vector<int>& v = per_t[(size_t)t];
                        if(!v.empty()) memcpy(cands + off[(size_t)t], v.data(), v.size() * sizeof(int));
                    }
                }
                return n_kept;
            }
        } catch(const std::bad_alloc &) {}
    }
#endif
    size_t n_kept = 0;
    for(size_t k = 0; k < n; k++) {
        const int j = cands[k];
        const auto *leaf = host_walk_shadow_mode_b_leaf(walk_shadow, shadow_n, j, radius_policy);
        if(particle_passes(j, pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale,
                           leaf && leaf->Ti_current == ti_now ? leaf : nullptr, tracks_shadow)) {cands[n_kept++] = j;}
    }
    return n_kept;
}

void mode_b_filter_candidates_post_drift(const double pos[3],
                                         double h_q,
                                         unsigned int type_mask,
                                         int search_mode,
                                         mode_b_radius_policy_t radius_policy,
                                         double j_reach_scale,
                                         std::vector<int>& cands)
{
    const size_t n_kept = mode_b_filter_candidates_post_drift_slice(
        pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale, cands.data(), cands.size());
    cands.resize(n_kept);
}

/* Batched Mode-B lazy drift over all queries' candidate lists. Memory is bounded by
 * stale candidate occurrences (never allocates or touches O(num_local) storage on tiny-N
 * calls). Separate from ghost_exchange.cc:gx_drift_distinct_add_rows because Mode B must
 * avoid both O(NumPart) stamp arrays and drift_particles_batch (no Kokkos/arena/counter).
 * Returns 0 on success, nonzero on OOM before drifting any particle so the caller can fall
 * back cleanly to the per-query mode_b_drift_and_filter_candidates() path. */
int mode_b_drift_distinct_candidates(const std::vector<std::vector<int>>& per_active_cands)
{
    const size_t n_queries = per_active_cands.size();
    if(n_queries == 0) return 0;
    const int num_local = ghost_get_num_local();
    if(num_local <= 0) return 0;
    size_t total_cands = 0;
    for(size_t aa = 0; aa < n_queries; aa++) {total_cands += per_active_cands[aa].size();}
    if(total_cands == 0) return 0;
    const integertime time1 = All.Ti_Current;
    int shadow_n = 0;
    const auto *walk_shadow = host_walk_shadow_geometry_ptr(&shadow_n);
    std::vector<int> drifted;
    try {
#ifdef _OPENMP
        const bool use_omp =
            gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, (long long)n_queries) ||
            gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)total_cands);
        if(use_omp) {
            const int nthr = std::max(1, gizmo_host_thread_count());
            const bool split_by_cand = (n_queries < (size_t)(2 * nthr)) && (total_cands >= 4096u);
            std::vector<size_t> q_off;
            if(split_by_cand) {
                q_off.resize(n_queries + 1, 0);
                for(size_t aa = 0; aa < n_queries; aa++) {q_off[aa + 1] = q_off[aa] + per_active_cands[aa].size();}
            }
            const int chunk = gizmo_omp_particle_chunk((long long)n_queries);
            std::vector<std::vector<int>> per_t((size_t)nthr);
            std::vector<std::vector<int>> buckets((size_t)nthr);
            int oom = 0;
            int used_threads = 0;
#pragma omp parallel num_threads(nthr)
            {
                const int tid = omp_get_thread_num();
                const int actual_nthr = omp_get_num_threads();
#pragma omp single
                used_threads = actual_nthr;
                std::vector<int> mine;
                if(split_by_cand) {
                    const size_t c_lo = (total_cands * (size_t)tid) / (size_t)actual_nthr;
                    const size_t c_hi = (total_cands * (size_t)(tid + 1)) / (size_t)actual_nthr;
                    if(c_lo < c_hi) {
                        size_t aa = (size_t)(std::upper_bound(q_off.begin(), q_off.end(), c_lo) - q_off.begin()) - 1u;
                        size_t pos_c = c_lo;
                        while(pos_c < c_hi && aa < n_queries && !__atomic_load_n(&oom, __ATOMIC_RELAXED)) {
                            const std::vector<int>& v = per_active_cands[aa];
                            const size_t k_start = pos_c - q_off[aa];
                            const size_t k_end = std::min(v.size(), c_hi - q_off[aa]);
                            for(size_t k = k_start; k < k_end; k++) {
                                const int j = v[k];
                                if(j >= 0 && j < num_local && mode_b_leaf_time(walk_shadow, shadow_n, j) != time1) {
                                    try {
                                        mine.push_back(j);
                                    } catch(const std::bad_alloc &) {
                                        __atomic_store_n(&oom, 1, __ATOMIC_RELAXED);
                                        break;
                                    }
                                }
                            }
                            pos_c = q_off[aa] + k_end;
                            aa++;
                        }
                    }
                } else {
#pragma omp for schedule(dynamic, chunk)
                    for(long long aa = 0; aa < (long long)n_queries; aa++) {
                        if(__atomic_load_n(&oom, __ATOMIC_RELAXED)) continue;
                        const std::vector<int>& v = per_active_cands[aa];
                        for(size_t k = 0; k < v.size(); k++) {
                            const int j = v[k];
                            if(j >= 0 && j < num_local && mode_b_leaf_time(walk_shadow, shadow_n, j) != time1) {
                                try {
                                    mine.push_back(j);
                                } catch(const std::bad_alloc &) {
                                    __atomic_store_n(&oom, 1, __ATOMIC_RELAXED);
                                    break;
                                }
                            }
                        }
                    }
                }
                if(!__atomic_load_n(&oom, __ATOMIC_RELAXED) && mine.size() > 1) {
                    std::sort(mine.begin(), mine.end());
                    mine.erase(std::unique(mine.begin(), mine.end()), mine.end());
                }
                per_t[(size_t)tid].swap(mine);
#pragma omp barrier
                /* Parallel range-bucketed merge/dedup across per_t[0..nthr-1] so
                 * cross-thread duplicates never trigger a serial sort. */
                if(!__atomic_load_n(&oom, __ATOMIC_RELAXED)) {
                    const int lo = (int)(((long long)tid * (long long)num_local) / actual_nthr);
                    const int hi = (int)(((long long)(tid + 1) * (long long)num_local) / actual_nthr);
                    std::vector<int> b;
                    try {
                        for(int src = 0; src < actual_nthr; src++) {
                            const std::vector<int>& sv = per_t[(size_t)src];
                            if(sv.empty()) continue;
                            auto it_lo = std::lower_bound(sv.begin(), sv.end(), lo);
                            auto it_hi = std::lower_bound(it_lo, sv.end(), hi);
                            if(it_lo != it_hi) b.insert(b.end(), it_lo, it_hi);
                        }
                        if(b.size() > 1) {
                            std::sort(b.begin(), b.end());
                            b.erase(std::unique(b.begin(), b.end()), b.end());
                        }
                        buckets[(size_t)tid].swap(b);
                    } catch(const std::bad_alloc &) {
                        __atomic_store_n(&oom, 1, __ATOMIC_RELAXED);
                    }
                }
            }
            if(oom) return 1;
            std::vector<size_t> boff((size_t)used_threads + 1, 0);
            for(int t = 0; t < used_threads; t++) boff[(size_t)t + 1] = boff[(size_t)t] + buckets[(size_t)t].size();
            const size_t total = boff[(size_t)used_threads];
            if(total > 0) {
                drifted.resize(total);
#pragma omp parallel for schedule(static) num_threads(used_threads) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)total))
                for(int t = 0; t < used_threads; t++) {
                    const std::vector<int>& b = buckets[(size_t)t];
                    if(!b.empty()) memcpy(drifted.data() + boff[(size_t)t], b.data(), b.size() * sizeof(int));
                }
            }
        } else
#endif
        {
            for(size_t aa = 0; aa < n_queries; aa++) {
                const std::vector<int>& v = per_active_cands[aa];
                for(size_t k = 0; k < v.size(); k++) {
                    const int j = v[k];
                    if(j >= 0 && j < num_local && mode_b_leaf_time(walk_shadow, shadow_n, j) != time1) {drifted.push_back(j);}
                }
            }
            if(drifted.size() > 1) {
                std::sort(drifted.begin(), drifted.end());
                drifted.erase(std::unique(drifted.begin(), drifted.end()), drifted.end());
            }
        }
    } catch(const std::bad_alloc &) {
        return 1;
    }

    const int n_drifted = (int)drifted.size();
    if(n_drifted <= 0) return 0;

    /* Pure host-side parallel drift over distinct indices (no Kokkos kernel, no arena_acquire,
     * no move_particles / g_global_drift_counter increment -- preserves Mode B contract). */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 256) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_drifted))
#endif
    for(int k = 0; k < n_drifted; k++) {
        drift_particle(drifted[k], time1);
    }
    gizmo_mark_lazy_drift_dirty_indices(drifted.data(), n_drifted);
    return 0;
}

/* Drift a walk's candidates to the current time, then keep exactly those that satisfy the query at
 * their current position and radius, in walk order.  Called only once no walk is running (callers run
 * their walks to completion first), since the walker reads a particle's clock and position plainly. */
void mode_b_drift_and_filter_candidates(const double pos[3],
                                        double h_q,
                                        unsigned int type_mask,
                                        int search_mode,
                                        mode_b_radius_policy_t radius_policy,
                                        double j_reach_scale,
                                        std::vector<int>& cands)
{
    if(cands.empty()) return;
    const int num_local = ghost_get_num_local();
    const integertime time1 = All.Ti_Current;
    int shadow_n = 0;
    const auto *walk_shadow = host_walk_shadow_geometry_ptr(&shadow_n);
    /* Fixed-size stack batch avoids heap allocation in the serial OOM fallback path. */
    int drifted[64];
    int n_drifted = 0;
    for(size_t k = 0; k < cands.size(); k++) {
        const int j = cands[k];
        /* drift_particle returns at once for a particle already current, so a j that several
         * queries reached is drifted once. */
        if(j >= 0 && j < num_local && mode_b_leaf_time(walk_shadow, shadow_n, j) != time1) {
            drift_particle(j, time1);
            drifted[n_drifted++] = j;
            if(n_drifted == 64) {
                gizmo_mark_lazy_drift_dirty_indices(drifted, n_drifted);
                n_drifted = 0;
            }
        }
    }
    /* drift_particle moves the KernelRadius of the particles it advanced, so the spatial index
     * must refresh those rows; a particle already current kept its own. */
    if(n_drifted > 0) {gizmo_mark_lazy_drift_dirty_indices(drifted, n_drifted);}
    mode_b_filter_candidates_post_drift(pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale, cands);
}
void mode_b_drift_and_filter_candidates_batch(const double *queries_4xN,
                                              size_t n_queries,
                                              unsigned int type_mask,
                                              int search_mode,
                                              mode_b_radius_policy_t radius_policy,
                                              double j_reach_scale,
                                              std::vector<std::vector<int>>& per_active_cands)
{
    if(n_queries == 0) {return;}
    if(n_queries < 64) {
        for(size_t aa = 0; aa < n_queries; aa++) {
            std::vector<int>& v = per_active_cands[aa];
            if(v.empty()) {continue;}
            mode_b_drift_and_filter_candidates(&queries_4xN[4 * aa], queries_4xN[4 * aa + 3], type_mask,
                                               search_mode, radius_policy, j_reach_scale, v);
        }
        return;
    }

    const int num_local = ghost_get_num_local();
    const integertime time1 = All.Ti_Current;
    int shadow_n = 0;
    const auto *walk_shadow = host_walk_shadow_geometry_ptr(&shadow_n);
    const bool tracks_shadow = gx_motion_target_tracks_shadow();
    /* Process in bounded query chunks so transient per-thread undrifted-candidate buffers stay
     * bounded even on dense overlapping queries; catch std::bad_alloc inside the OpenMP region
     * and fall back cleanly to the serial per-query helper before any drift in the failed chunk. */
    static constexpr size_t MODE_B_BATCH_CHUNK_QUERIES = 2048;

    for(size_t chunk_beg = 0; chunk_beg < n_queries; chunk_beg += MODE_B_BATCH_CHUNK_QUERIES) {
        const size_t chunk_end = (chunk_beg + MODE_B_BATCH_CHUNK_QUERIES < n_queries)
                                 ? (chunk_beg + MODE_B_BATCH_CHUNK_QUERIES) : n_queries;
        const int chunk_n = (int)(chunk_end - chunk_beg);
        if(chunk_n <= 0) {continue;}
        bool chunk_oom = false;
        std::vector<int> uniq_drift;
        try {
#ifdef _OPENMP
            const int collect_omp = gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, (long long) chunk_n);
            if(collect_omp) {
                const int max_t = omp_get_max_threads();
                std::vector<std::vector<int>> thr_drift((size_t) max_t);
                int oom_flag = 0;
                #pragma omp parallel num_threads(max_t)
                {
                    const int tid = omp_get_thread_num();
                    std::vector<int>& loc = thr_drift[(size_t) tid];
                    #pragma omp for schedule(dynamic, 32)
                    for(long long aa = (long long)chunk_beg; aa < (long long)chunk_end; aa++) {
                        if(__atomic_load_n(&oom_flag, __ATOMIC_RELAXED)) {continue;}
                        const std::vector<int>& v = per_active_cands[aa];
                        try {
                            for(size_t k = 0; k < v.size(); k++) {
                                const int j = v[k];
                                if(j >= 0 && j < num_local && mode_b_leaf_time(walk_shadow, shadow_n, j) != time1) {loc.push_back(j);}
                            }
                        } catch(const std::bad_alloc &) {
                            __atomic_store_n(&oom_flag, 1, __ATOMIC_RELAXED);
                        }
                    }
                }
                if(oom_flag) {
                    chunk_oom = true;
                } else {
                    size_t tot = 0;
                    for(int t = 0; t < max_t; t++) {
                        std::vector<int>& loc = thr_drift[(size_t) t];
                        if(loc.size() > 1) {
                            std::sort(loc.begin(), loc.end());
                            loc.erase(std::unique(loc.begin(), loc.end()), loc.end());
                        }
                        tot += loc.size();
                    }
                    uniq_drift.reserve(tot);
                    for(int t = 0; t < max_t; t++) {
                        uniq_drift.insert(uniq_drift.end(), thr_drift[(size_t) t].begin(), thr_drift[(size_t) t].end());
                        std::vector<int>().swap(thr_drift[(size_t) t]);
                    }
                }
            } else
#endif
            {
                for(size_t aa = chunk_beg; aa < chunk_end; aa++) {
                    const std::vector<int>& v = per_active_cands[aa];
                    for(size_t k = 0; k < v.size(); k++) {
                        const int j = v[k];
                        if(j >= 0 && j < num_local && mode_b_leaf_time(walk_shadow, shadow_n, j) != time1) {uniq_drift.push_back(j);}
                    }
                }
            }
        } catch(const std::bad_alloc &) {
            chunk_oom = true;
        }

        if(chunk_oom) {
            std::vector<int>().swap(uniq_drift);
            for(size_t aa = chunk_beg; aa < chunk_end; aa++) {
                std::vector<int>& v = per_active_cands[aa];
                if(v.empty()) {continue;}
                mode_b_drift_and_filter_candidates(&queries_4xN[4 * aa], queries_4xN[4 * aa + 3], type_mask,
                                                   search_mode, radius_policy, j_reach_scale, v);
            }
            continue;
        }

        /* Phase 2: deduplicate and drift unique local candidates in parallel OpenMP, then mark
         * kernel-radius dirty once. Preserves the Mode B corridor invariant (no global drift, no
         * arena acquire, no Kokkos fence). */
        if(!uniq_drift.empty()) {
            std::sort(uniq_drift.begin(), uniq_drift.end());
            uniq_drift.erase(std::unique(uniq_drift.begin(), uniq_drift.end()), uniq_drift.end());
            const int n_drift = (int)uniq_drift.size();
#ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 128) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_drift))
#endif
            for(int k = 0; k < n_drift; k++) {
                drift_particle(uniq_drift[k], time1);
            }
            gizmo_mark_lazy_drift_dirty_indices(uniq_drift.data(), (int) n_drift);
        }

        /* Phase 3: filter every query's candidate vector in parallel in exact walk order (P[] is now
         * strictly read-only at time1). */
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 32) if(gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, (long long) chunk_n))
#endif
        for(long long aa = (long long)chunk_beg; aa < (long long)chunk_end; aa++) {
            std::vector<int>& v = per_active_cands[aa];
            if(v.empty()) {continue;}
            const double *pos = &queries_4xN[4 * aa];
            const double h_q  = queries_4xN[4 * aa + 3];
            size_t n_kept = 0;
            for(size_t k = 0; k < v.size(); k++) {
                const int j = v[k];
                const auto *leaf = host_walk_shadow_mode_b_leaf(walk_shadow, shadow_n, j, radius_policy);
                if(particle_passes(j, pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale,
                                   leaf && leaf->Ti_current == time1 ? leaf : nullptr, tracks_shadow)) {v[n_kept++] = j;}
            }
            v.resize(n_kept);
        }
    }
}
