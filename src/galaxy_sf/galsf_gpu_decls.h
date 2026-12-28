/* galsf_gpu_decls.h — consolidated GPU dispatch declarations for galaxy_sf
 * kernels: thermal_fb, mechanical_fb, radfb_local (radiation_pressure_winds).
 * dm_dispersion is now runner-ported (dm_dispersion_loop.h) and has no GPU
 * dispatch header. Originally merged four
 * single-line headers (radfb_local_gpu.h / thermal_fb_gpu.h /
 * mechanical_fb_gpu.h / dm_dispersion_gpu.h); dm_dispersion_gpu.h retired 3d.D.
 *
 * Each section preserves its original feature gate.  Includers should pull
 * this single header instead of the per-kernel headers.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */
#ifndef GALSF_GPU_DECLS_H
#define GALSF_GPU_DECLS_H

#include "mechanical_fb_types.h"  /* full struct MechFBGasDelta */

/* thermal_fb GPU decls retired: thermal_fb_evaluate_gpu
 * removed entirely; the runner-template caller in thermal_fb.cc replaces it.
 * Declaration intentionally NOT redeclared here. */

/* ---- mechanical_fb — runner-template ported.
 * Runs all 6 modes (-2, -1, 0, 1, 2, 3) of the default-scheme addFB_evaluate
 * via MechFBSpec on the neighbor-loop runner; toplevel
 * mechanical_fb_calc_toplevel calls mechfb_run_iterative below.  All Kokkos /
 * SharedSpace / runner contact is encapsulated inside galaxy_sf/mechfb_loop.cc
 * so this header (and mechanical_fb.cc, compiled non-GPU) does not need Kokkos.
 * The legacy mechanical_fb_evaluate_gpu evaluator was retired together with
 * galaxy_sf/mechanical_fb_gpu.cc. ---- */
struct MechFBCallScalars;
/* Host-side builder for MechFBCallScalars.  Used by
 * MechFBSpec::populate_call_scalars so cosmology / unit-factor / CR-rigidity
 * values are read through the same scalars struct instead of bare All.*.
 * Defined in galaxy_sf/mechfb_loop.cc. */
void mechfb_fill_call_scalars(struct MechFBCallScalars *scalars);
int  mechfb_compute_num_modes(void);
/* Persistent grow-only gas-delta buffer replacing per-step alloc + O(N_gas) zero
 * + free; mechfb_reset_one_gas_delta re-zeros one drained cell (SSOT). */
struct MechFBGasDelta *mechfb_get_persistent_gas_delta(int n_gas);
void mechfb_reset_one_gas_delta(struct MechFBGasDelta *p, int j);
int  mechfb_take_touched_local_gas(int **out_buf, int *out_count);
void mechfb_release_touched_tracker(void);
void mechfb_run_iterative(int *active_list, int num_active,
                          struct MechFBGasDelta *LocalGasMechFBInfoTemp,
                          int n_gas,
                          const int *active_modes = nullptr,
                          int num_active_modes = 0);
/* determine_where_SNe_occur's event draws over this step's active particles, on the device. Returns 1 when the
 * device did them (diag = this rank's {dtmean, rmean, ptotal, nhosttotal, ntotal, npossible} sums, *bad_age_bins =
 * stars whose age had no age-tracer bin, *any_event_out = 1 if any active non-gas particle has a non-zero event count)
 * or the run is stopping; 0 when nothing was changed and the caller must draw them on the host (CPU backend,
 * host-resident particles, a model with host-only rates, or no device memory). */
int  mechfb_eventrates_device(double diag[6], long *bad_age_bins, int *any_event_out);
/* Device-side non-gas candidate filter for determine_where_SNe_occur when event draws stay on host.
 * Returns 1 on success (caller frees *selected_out via free()), 0 to fall back to host scan. */
int  mechfb_filter_event_candidates_device(int **selected_out, int *num_selected_out);
/* Shared admission predicate for mechfb_select_active_device (used by closing-kick overlap and selector). */
int  mechfb_select_active_device_will_admit(int n_act);
/* Post-kick active-source selection and per-mode activity mask for mechanical_fb_calc_toplevel on device.
 * Pure read-only: returns 1 on success (caller frees *selected_out via free()), 0 to fall back to host. */
int  mechfb_select_active_device(int **selected_out, int *num_selected_out,
                                 int mode_loc[6], int max_modes);
/* Frees the event-draw scratch it keeps between steps (device teardown; idempotent). */
void mechfb_eventrates_release(void);


/* ---- radfb_local: radiation_pressure_winds — runner-template ported.
 * Toplevel
 * radiation_pressure_winds_consolidated lives in galaxy_sf/radfb_rp_loop.cc;
 * core/proto.h carries its forward decl. Legacy radiation_pressure_winds_gpu
 * thin-wrapper retired in the radfb_local cleanup commit. ---- */
void radfb_rp_release_persistent_buffers(void);

#ifdef GALSF_FB_FIRE_RT_HIIHEATING
#include <cstddef>
/* Ordered Type-only candidates. The host view is borrowed until the next call. */
bool hii_borrow_device_candidates(const int *&selected, std::size_t &count);
#endif


/* ---- dm_dispersion (GALSF_SUBGRID_WINDS, scaling==2) ----
 * Legacy dispdens_gpu_out / disp_density_evaluate_gpu retired by
 * DMDispersionSpec (3d.D port). galaxy_sf/dm_dispersion_loop.{h,cc}
 * is the replacement; dm_dispersion_gpu.cc has been deleted.
 * -------------------------------------------------------------------- */

#endif /* GALSF_GPU_DECLS_H */
