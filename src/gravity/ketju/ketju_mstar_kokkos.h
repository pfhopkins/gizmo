/* Copyright (c) 2026 Ulrich Steinwandel
   Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
/* KETJU: the interface to the MSTAR library (mstar::mstar of ketju-integrator, installed at KETJU_PATH) */
#ifndef KETJU_MSTAR_KOKKOS_H
#define KETJU_MSTAR_KOKKOS_H
#ifdef KETJU_REGULARIZATION
#include <mpi.h>
#include <ketju_integrator/ketju_integrator.h> /* struct ketju_system: the data of one group of bodies (installed with MSTAR) */

void kj_mstar_startup(void); /* at start-up on every task: the MSTAR commit in the run log; stops for an install without MPI */
/* One group of bodies. All tasks of comm create it with the same numbers of bodies and call the others together; task 0 of comm
   holds the input state and integrates, and the final state is then the same on all of them. The state, G and c are in one
   consistent unit system (ketju_coupling.cc). */
void kj_mstar_create_system(struct ketju_system *R, int num_pn_particles, int num_other_particles, MPI_Comm comm);
void kj_mstar_run_integrator(struct ketju_system *R, double time_interval); /* MSTAR ends within options->output_time_relative_tolerance x time_interval: physical_state->time is the time reached */
void kj_mstar_free_system(struct ketju_system *R);
/* ketju_coupling.cc */
void ketju_state_change_units(struct ketju_system *R, int to_mstar);
void ketju_set_constants(struct ketju_system *R);
#endif
#endif
