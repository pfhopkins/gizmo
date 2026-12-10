/* Multi-island local-clock and statistical phase-space orbit engine.
 *
 * Discovers an arbitrary number K of dense bound collisionless islands
 * (star clusters, galaxy bulges/cores, compact substructures) anywhere in the
 * simulation domain, decouples their fast internal orbits from the global
 * timestep hierarchy via exact external-acceleration splitting
 * (a_ext = a_tree - a_int), moves inactive islands coherently along CoM(t)
 * via ordinary GIZMO drift with zero fine-tick overhead, and integrates each
 * island on its private local clock (Tier 1 exact KDK or Tier 2 O(N) phase-
 * advance jump) at coarse window boundaries.
 */
#ifndef GIZMO_ML_LOCAL_ISLANDS_H
#define GIZMO_ML_LOCAL_ISLANDS_H

#include <stddef.h>
#include "../math_types/vec3.h"

#define ML_MAX_ISLANDS 256

struct LocalIslandDesc
{
    unsigned int island_id;     /* 1..ML_MAX_ISLANDS (0 = not promoted) */
    unsigned int gen;           /* monotonic window generation */
    int owner_rank;             /* MPI rank that runs this island's local solve */
    int n_members;              /* global member count in this island */
    int tier;                   /* 1 = exact local-clock KDK, 2 = O(N) phase jump */
    int group_timebin;          /* shared aligned coarse timebin */
    int active;                 /* nonzero while an open window is in flight */
    int closed;                 /* nonzero once current window has been closed/materialized */
    long long ti_open;          /* window opening integer tick */
    long long ti_close;         /* window closing integer tick */
    double mass;                /* total bound island mass */
    double r50;                 /* half-mass radius */
    double tdyn;                /* internal dynamical time */
    double virial;              /* 2T / |W| at admission */
    double gamma_tide;          /* external-to-internal tidal ratio */
    double h_soft;              /* representative force softening (ForceSoftening) */
    double com_pos[3];          /* CoM position at window open */
    double com_vel[3];          /* CoM velocity after kick1 */
    double com_acc[3];          /* CoM external acceleration */
};

#if defined(ML_LOCAL_ISLANDS) && defined(ML_SMOOTH_ORBIT)
#error "ML_LOCAL_ISLANDS and ML_SMOOTH_ORBIT are mutually exclusive; enable only one."
#endif

#ifdef ML_LOCAL_ISLANDS
void ml_local_islands_init(void);
void ml_local_islands_finalize(void);
void ml_local_islands_prepare_step(void);
void ml_local_islands_open_windows(void);
void ml_local_islands_close_due_windows(void);
void ml_local_islands_snapshot_begin(void);
void ml_local_islands_snapshot_end(void);
void ml_local_islands_refresh_ext_accel_before_kick2(void);
void ml_local_islands_restart_buffer(void **ptr, size_t *nbytes);
void ml_local_islands_post_restart(void);
void ml_local_islands_apply_frame_shift(const double delta[3]);
void ml_local_islands_rescale_timeline(void);
int  ml_local_islands_get_timebin(unsigned int island_id, unsigned int gen);
int  ml_local_islands_is_member_active(int i);
#endif

#endif /* GIZMO_ML_LOCAL_ISLANDS_H */
