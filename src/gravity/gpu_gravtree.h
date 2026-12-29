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
struct StepActiveDeviceView;
int gpu_gravtree_walk_primary(int *host_candidates_left, const struct StepActiveDeviceView *active,
                              int *processed_zeroed);
/* Return pre-filtered ActiveParticleList positions from the most recent
 * gpu_gravtree_walk_primary() call when it routed candidates to the host walk.
 * Returns the count (0 if unavailable or already walked on device). */
int gpu_gravtree_host_candidates(const int **pos_out);
/* Per-particle last-walk interaction count predictor for heavy-straggler GPU override
 * (GravityHostWalkMaxWork). Epoch-stamped; invalidated on domain/rearrange/peano. */
void gravity_last_ninter_invalidate(void);
void gravity_last_ninter_free(void);
void gravity_last_ninter_prepare(int nslots);
void gravity_last_ninter_record(int target, int n_interactions);
unsigned int gravity_last_ninter_get(int target);
void gravity_last_ninter_note_active_means(const int *active_list, int n_active, const float *grav_work_start,
                                           double *gravwork_delta_sum_out = nullptr);
int  gravity_walk_should_override_host_to_gpu(const int *idx, int n_active);
/* Release idle HBM leaf-pack cache under device memory pressure (called by gizmo_device_has_room). */
int  gpu_gravtree_hbm_trim_if_idle(void);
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

/* HBM-resident gravity bookkeeping & finalization helpers (device-resident particle storage). */
int gpu_refresh_old_acc(void);
int gpu_gravtree_prewalk_init(const int *active_list, int n_active, int hermite_only,
                              unsigned char *frozen_cand_out,
                              float *grav_work_out, signed char *grav_work_bin_out,
                              MyFloat *feedback_time_out,
                              MyFloat *stellar_r_out, MyFloat *stellar_cand_out);
int gpu_gravtree_prewalk_init_resident(int n_active, int hermite_only,
                                       int want_frz, int want_wrk, int want_fb, int want_st);
int gpu_gravtree_finalize(const int *active_list, int n_active, int hermite_only,
                          int update_old_acc, const unsigned char *frozen_cand,
                          int *binary_replay_ii_out, int binary_replay_cap,
                          int *n_binary_replay_out);
int gpu_gravtree_finalize_ex(const int *active_list, int n_active, int hermite_only,
                             int update_old_acc, const unsigned char *frozen_cand,
                             int *binary_replay_ii_out, int binary_replay_cap,
                             int *n_binary_replay_out, int defer_fence);
const unsigned char *gravity_treeforce_candidate_frozen_data(int *n_out);
void gravity_frozen_require_host(void);
int  gpu_gravtree_materialize_frozen_host(unsigned char *frozen_out, int n_active);
int  gpu_gravtree_materialize_work_host(float *grav_work_out, signed char *grav_work_bin_out,
                                        MyFloat *feedback_time_out,
                                        MyFloat *stellar_r_out, MyFloat *stellar_cand_out,
                                        int n_active);

#ifdef __cplusplus
}
struct StepActiveDeviceView;
/* True iff TreeforceCandidateFrozen was frozen for the exact same active-list view/order. */
bool gravity_treeforce_candidate_frozen_matches_active(const StepActiveDeviceView &view);
/* True iff a device-resident frozen receipt is live for `view` (or !ADAPTIVE_TREEFORCE_UPDATE). */
bool gpu_gravtree_has_resident_frozen(const StepActiveDeviceView &view);
/* Begin/end per-call device-resident gravity active-list receipt. */
void gpu_gravtree_begin_active_receipt(const StepActiveDeviceView &view);
void gpu_gravtree_end_active_receipt(void);
/* Pin/unpin live active receipt against mid-call HBM trims while device-only snapshots are sole truth. */
void gpu_gravtree_pin_active_receipt(bool pin);
/* Borrow device-resident TreeforceCandidateFrozen retained across gravity_tree() -> selfshield. */
const unsigned char *gpu_gravtree_borrow_frozen_device(const StepActiveDeviceView &view, int *n_out);
/* Record an asynchronous default-stream consumer of the borrowed device_frozen buffer. */
void gpu_gravtree_note_frozen_device_use(void);
/* Release only device_work at the end of gravity_tree(), keeping device_frozen for selfshield. */
void gpu_gravtree_end_work_receipt(void);
/* Per-target GPU shortfall subset replay (Stage 124 OTH-04+02):
 * After let_patch_shortfalls() patches truncated subtrees in place, replay ONLY the targets
 * that encountered a truncated aggregate on GPU without host bounce or full active-set rewalk. */
bool gpu_gravtree_shortfall_replay_ready(int *n_targets_out);
bool gpu_gravtree_prepare_shortfall_replay(StepActiveDeviceView *sf_view_out, double *costtotal_delta_out);
int  gpu_gravtree_walk_shortfall_subset(int *host_candidates_left, const StepActiveDeviceView *subset);
#ifdef STELLAR_DILATION_LOCAL_FRAME
/* Device-resident StellarDilationCandidate evaluation after analytic/PM forces. */
bool gpu_gravtree_compute_stellar_dilation_candidate(void);
#endif
#endif

/* One committed walk of target p, as work for the next domain decomposition: its interactions added
 * to p.GravWork, and the timebin it walked on kept if it is the smallest so far. Shared SSOT helper
 * used by both host and device walk commits. */
static KOKKOS_INLINE_FUNCTION void gravity_record_walk_work_P(struct particle_data &p, int n_interactions)
{
    p.GravWork += (float) n_interactions;
    p.MinGravWorkBin = min_work_bin(p.MinGravWorkBin, (signed char) p.TimeBin);
}

static inline void gravity_record_walk_work(int i, int n_interactions)
{
    gravity_record_walk_work_P(P[i], n_interactions);
}

static KOKKOS_INLINE_FUNCTION uint64_t gravity_last_ninter_pack(uint32_t epoch, int n_interactions)
{
    const uint32_t val = (n_interactions > 0) ? (uint32_t) n_interactions : 0u;
    return ((uint64_t) epoch << 32) | (uint64_t) val;
}

#endif /* GIZMO_GPU_GRAVTREE_H */
