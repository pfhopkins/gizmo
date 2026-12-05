/* KETJU: ketju_create_system / ketju_run_integrator / ketju_free_system on the C++/Kokkos MSTAR library
 * (mstar::System, ketju-integrator, a separate install at KETJU_PATH). The C structs of ketju_integrator.h (the C interface header, installed with MSTAR; the C library is not used) stay GIZMO's data model; the state is
 * integrated on rank 0 of the region's communicator and broadcast with KETJU_MSTAR_SINGLE_TASK; by default regions of KETJU_MSTAR_MPI_MIN_N or more
 * bodies by all tasks of the communicator together (host and device engines), result bitwise that of one task), with the C library's semantics (merger records,
 * extra-data and collision_radius reordering, accumulating step counters, abort on max_step_count). */
#ifndef KETJU_MSTAR_KOKKOS_H
#define KETJU_MSTAR_KOKKOS_H
#ifdef KETJU_REGULARIZATION
#include <ketju_integrator/ketju_integrator.h>

void kj_mstar_create_system(struct ketju_system *R, int num_pn_particles, int num_other_particles, MPI_Comm comm);
void kj_mstar_run_integrator(struct ketju_system *R, double time_interval);
void kj_mstar_free_system(struct ketju_system *R);
void kj_mstar_startup(void); /* start-up, every task: MSTAR commit in the log, stop 7813 for an install without MPI sharing */

#endif
#endif
