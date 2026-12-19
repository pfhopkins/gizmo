#ifndef GIZMO_GPU_FORCE_UPDATE_H
#define GIZMO_GPU_FORCE_UPDATE_H

#include <stddef.h>
#include <stdint.h>

struct DomainKickPacked;
bool gpu_force_kick_direct_candidate(bool apply, bool device_source, int local_count);
bool gpu_force_kick_exchange_device(int local_count, int total, int *counts,
                                    int *offsets, bool sort_send);
const DomainKickPacked *gpu_force_kick_stage_send(int count, bool sort_send);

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

#endif
