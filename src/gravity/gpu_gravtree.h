/* gpu_gravtree.h
 *
 * Core gravity tree walk on GPU (no optional payloads).
 *
 * Runs BEFORE the OpenMP-parallelized CPU primary loop (gravity_primary_loop)
 * as an opportunistic accelerator. For each active particle:
 *   - GPU thread walks the local tree using the SoA mirror.
 *   - If it encounters a pseudo-particle (remote node owned by another rank),
 *     it sets failed[i]=1 and exits. The host then leaves ProcessedFlag[i]
 *     unset so the CPU primary loop handles it (with the existing MPI export
 *     machinery, unchanged).
 *   - If it completes successfully, it writes P[i].GravAccel and sets
 *     ProcessedFlag[i]=1 so the CPU loop skips it.
 *
 * GPU gravity tree (always active on Kokkos builds). PMGRID, ADAPTIVE_GRAVSOFT_*,
 * EVALPOTENTIAL, RT/SINK/SINGLE_STAR/CR/TIDAL/JERK payloads, periodic Ewald,
 * HERMITE/ATFU, and FIRE_BHS MencInRcrit are all supported via the
 * LET work.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#ifndef GIZMO_GPU_GRAVTREE_H
#define GIZMO_GPU_GRAVTREE_H

#ifdef __cplusplus
extern "C" {
#endif

/* Run the GPU pre-pass over all active particles.
 *
 * Called from gravity_tree() before the primary_loop OpenMP fan-out. Updates
 * P[i].GravAccel and ProcessedFlag[i] for successful particles. Particles
 * that hit a pseudo-particle (remote node) are left untouched, so the
 * existing CPU primary loop handles them as usual.
 *
 * Returns the number of particles that completed successfully on GPU. When
 * the build lacks Kokkos, this is an unconditional no-op
 * (returns 0) so callers in gravity_tree() stay simple.
 * host_candidates_left (may be NULL) receives how many walk candidates this
 * pass leaves to the host loop -- an upper bound on any early return. */
int gpu_gravtree_walk_primary(int *host_candidates_left);
/* The device schedule the last primary walk used on this rank, written into the per-call timings
 * record. It carries the row the call ASKED for and the row it actually ran, because the two
 * differ exactly when the backend could not launch the requested one -- and a pricing arm that
 * cannot see that difference is reading a measurement of a shape nobody chose. Mode FLAT with
 * zeros is a call that took the ordinary one-lane-per-target walk.
 */
/* Which device schedule ran. 0 = one lane per target, the target's own serial walk (the ordinary
 * schedule: a dense call whose targets reach about half the device's lanes, a call whose packet row
 * cannot be launched, and the replay of a packet that gives up); 1 = one walker
 * per team with the members sharing its traversal; 2 = one target per team with the team's lanes
 * sharing that target's traversal. -1 when no device walk ran at all.
 *
 * None of these is a routing decision: every one of them is on the device, and which of them ran
 * says nothing about whether the call could have gone to the host. */
#define GRAV_PACKET_MODE_NONE        (-1)
#define GRAV_PACKET_MODE_FLAT         0
#define GRAV_PACKET_MODE_PACKET       1
#define GRAV_PACKET_MODE_COOPERATIVE  2

struct gpu_grav_packet_shape_t {
    int mode;              /* one of the above */
    int team;              /* threads in the team */
    int q_dev;             /* members (targets) per packet */
    int n_walkers;         /* threads that traverse; 1 is the depth-first single-walker traversal */
    int frontier;          /* items the shared frontier holds */
    int chunk;             /* records held between flushes */
    int steps_per_round;   /* node steps a walker takes before the round boundary */
    int row_requested;
    int row_effective;
    long long scratch_bytes;
    int team_max;          /* flat walk: the largest team this backend allows with its slots, -1 when the team form was not tried */
    int stragglers;        /* flat walk: targets exceeding the per-target step cap handed off to cooperative teams */
};
void gpu_gravtree_packet_shape(struct gpu_grav_packet_shape_t *out);

/* Packets the device engine gave up on the last primary walk, by reason, so that a traversal
 * exhausting the engine's continuation budget is visible instead of being a silent slow path.
 * Slot 0 is unused; the rest follow the engine's own reason order (malformed index,
 * pseudo-particle, no continuation, unusable record, no progress in a round). Zero on a
 * host-routed call. */
#define GRAV_PACKET_FAIL_REASON_SLOTS 6
void gpu_gravtree_packet_failures(long long *out, int n);
int  gpu_gravtree_packet_failure_reasons(void);

/* GPU Ewald-correction walk. Called from gravity_tree() when Ewald_iter==1
 * (pure-tree periodic, BOX_PERIODIC && !GRAVITY_NOT_PERIODIC && !PMGRID).
 * Mirrors force_treeevaluate_ewald_correction mode=0: walks the local tree a
 * second time, accumulates the periodic-image correction via trilinear
 * interpolation of the fcorrx/y/z look-up tables, and adds the result to
 * P[i].GravAccel.
 *
 * Only the local tree walk runs on GPU. Pseudo-particle hits leave
 * ProcessedFlag unset, so the CPU Ewald secondary loop finishes those via
 * MPI export.  No-op when the build lacks Kokkos. Returns
 * number of successfully walked targets. */
int gpu_ewald_walk_primary(void);

/* Invalidate the GPU gravity walk's compact source-emitter index cache after
 * an in-place particle type conversion (called from force_tree_note_type_presence). */
void gpu_grav_invalidate_source_emitters(void);

#ifdef __cplusplus
}

/* Fill per-particle RT/sink/CR gravity-tree source arrays on the default execution space
 * via the SSOT gravtree_fill_particle_source_inputs() helper.  Available when
 * GRAVTREE_SOURCE_LAZY_SUPPORTED is enabled; returns 0 on completion, 1 if device-side
 * source helpers are unavailable (caller falls back to host loop).  Any unused payload
 * pointer may be NULL.  All non-NULL output buffers must be accessible from the default
 * execution space. */
int gpu_grav_fill_source_inputs_device(int N, struct particle_data *P_dev, struct gas_cell_data *CellP_dev,
                                       MyFloat *d_src_lum, double *d_src_lum_G0, double *d_src_lum_ion,
                                       MyFloat *d_bh_lum, Vec3<MyFloat> *d_bh_angle, MyFloat *d_cr_inject);
#endif

/* One committed walk of target i, as work for the next domain decomposition: its interactions added
 * to P[i].GravWork, the timebin it walked on kept if it is the smallest so far, and the single-walk
 * count recorded in the host-DRAM predictor for work-aware GPU offload (no-op when disabled). The
 * host and the device walk both record through here (or the UVM device scatter equivalent), so a
 * step split between them adds one measure. */
static inline void gravity_record_walk_work(int i, int n_interactions)
{
    P[i].GravWork += (float) n_interactions;
    P[i].MinGravWorkBin = min_work_bin(P[i].MinGravWorkBin, (signed char) P[i].TimeBin);
    gravity_last_ninter_record(i, n_interactions);
}

#endif /* GIZMO_GPU_GRAVTREE_H */
