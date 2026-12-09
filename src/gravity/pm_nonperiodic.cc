#include <mpi.h>
#include <vector>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>


/*! \file pm_nonperiodic.c
 *  \brief code for non-periodic FFT to compute long-range PM force
 */

/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified
 * significantly by Phil Hopkins (phopkins@caltech.edu) for GIZMO, and rewritten for new libraries.
 * Mike Grudic has also made major revisions to code the Hermitian calculations and binary timestepping.
 */


#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "pm_highres_region.h"   /* pmforce_is_particle_high_res SSOT (shared with the gravity tree walks) */

#ifdef PMGRID
#if !defined (BOX_PERIODIC) || defined (PM_PLACEHIGHRESREGION)

#include "myfftw3.h"

#ifndef GRIDBOOST
#define GRIDBOOST 2
#endif
#define  GRID  (GRIDBOOST*PMGRID)
#define  GRID2 (2*(GRID/2 + 1))


#if (GRID > 1024)
typedef long long large_array_offset;
#else
typedef unsigned int large_array_offset;
#endif

#define d_fftw_real fftw_real

static fftw_plan fft_forward_plan, fft_inverse_plan;
static fftw_plan fft_forward_kernel1_plan;
static int slab_to_task[GRID];
static ptrdiff_t *slabs_per_task;
static ptrdiff_t *first_slab_of_task;
static ptrdiff_t slabstart_x, nslab_x, slabstart_y, nslab_y;
static ptrdiff_t fftsize, maxfftsize;
static MPI_Datatype MPI_TYPE_PTRDIFF; 
static fftw_real *kernel[2], *rhogrid, *forcegrid, *workspace;
static fftw_complex *fft_of_kernel[2], *fft_of_rhogrid;
static d_fftw_real *d_rhogrid, *d_forcegrid, *d_workspace;
void pm_nonperiodic_transposeA(fftw_real * field, fftw_real * scratch);
void pm_nonperiodic_transposeB(fftw_real * field, fftw_real * scratch);
int pm_nonperiodic_compare_sortindex(const void *a, const void *b);

#if !defined(BOX_PERIODIC)
static fftw_plan fft_forward_kernel0_plan;
#endif
#ifdef DM_SCALARFIELD_SCREENING
static fftw_plan fft_forward_kernel_scalarfield0_plan, fft_forward_kernel_scalarfield1_plan;
#endif

#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
static fftw_real *tidal_workspace;
static fftw_real *d_tidal_workspace;
static int pm_nonperiodic_potential_valid_grnr = -1;
#endif

#ifdef DM_SCALARFIELD_SCREENING
static fftw_real *kernel_scalarfield[2];
static fftw_complex *fft_of_kernel_scalarfield[2];
#endif

#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
void pm_nonperiodic_transposeAz(fftw_real * field, fftw_real * scratch);
void pm_nonperiodic_transposeBz(fftw_real * field, fftw_real * scratch);
#endif

static struct part_slab_data
{
  large_array_offset globalindex;
  int partindex;
  int localindex;
} *part;

static int *part_sortindex;

/*! The unique mesh cells of the sorted cell list. part_sortindex orders the num_on_grid entries by cell; a new field point
 *  starts at every entry whose cell differs from the previous one. */
static inline int pm_nonperiodic_new_cell(int i)
{
  return (i == 0) || (part[part_sortindex[i]].globalindex != part[part_sortindex[i - 1]].globalindex);
}
/*! How many field points (unique cells) the sorted cell list holds. */
static long pm_nonperiodic_count_field_points(long num_on_grid)
{
  const int threaded = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) num_on_grid / 8);
  long long n = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:n) if(threaded)
#endif
  for(long i = 0; i < num_on_grid; i++) {n += pm_nonperiodic_new_cell((int) i);}
  return (long) n;
}
/*! Link every cell-list entry to its field point (part[].localindex = the field point's index in cell order), record each
 *  field point's cell, and count the field points on each rank's slabs (localfield_count) with each rank's first one
 *  (localfield_first, set only where the count is nonzero). Returns the number of field points. The same result as one
 *  serial scan: the index of entry i is the number of new cells in (0, i], a prefix sum over contiguous thread blocks;
 *  field points are in cell order and slabs belong to ranks in order, so each rank's field points are one run. */
static long pm_nonperiodic_link_field_points(long num_on_grid, large_array_offset *localfield_globalindex,
                                         int *localfield_first, int *localfield_count)
{
  for(int t = 0; t < NTask; t++) {localfield_first[t] = 0; localfield_count[t] = 0;}
  if(num_on_grid <= 0) {return 0;}
  const int threaded = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) num_on_grid / 8);
  int nthreads = 1;
#ifdef _OPENMP
  if(threaded) {nthreads = omp_get_max_threads();}
#endif
  std::vector<long long> block_new(nthreads + 1, 0);
  int nthreads_used = 1;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(threaded)
#endif
  {
    int tid = 0, nt = 1;
#ifdef _OPENMP
    tid = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
    const long long lo = (long long) num_on_grid * tid / nt, hi = (long long) num_on_grid * (tid + 1) / nt;
    long long c = 0;
    for(long long i = lo; i < hi; i++) {if(i > 0 && pm_nonperiodic_new_cell((int) i)) {c++;}}
    block_new[tid + 1] = c;
#ifdef _OPENMP
#pragma omp barrier
#pragma omp single
#endif
    {for(int b = 1; b <= nt; b++) {block_new[b] += block_new[b - 1];} nthreads_used = nt;}
    long long k = block_new[tid];   /* new cells in (0, lo) */
    for(long long i = lo; i < hi; i++)
      {
        const int is_new = pm_nonperiodic_new_cell((int) i);
        if(i > 0 && is_new) {k++;}
        part[part_sortindex[i]].localindex = (int) k;
        if(is_new) {localfield_globalindex[k] = part[part_sortindex[i]].globalindex;}
      }
  }
  const long num_field_points = (long) block_new[nthreads_used] + 1;
  for(long f = 0; f < num_field_points; f++)
    {
      const int task = slab_to_task[localfield_globalindex[f] / (GRID * GRID2)];
      if(localfield_count[task] == 0) {localfield_first[task] = f;}
      localfield_count[task]++;
    }
  return num_field_points;
}

/*! Zero n elements of a non-periodic mesh array on all threads when large. */
static void pm_nonperiodic_zero(d_fftw_real *a, ptrdiff_t n)
{
  const int threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threaded)
#endif
  for(ptrdiff_t k = 0; k < n; k++) {a[k] = 0;}
}

/*! Copy n mesh elements between non-periodic slab arrays on all threads when large. */
static void pm_nonperiodic_copy_grid(fftw_real *dst, const fftw_real *src, ptrdiff_t n)
{
  const int threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threaded)
#endif
  for(ptrdiff_t k = 0; k < n; k++) {dst[k] = src[k];}
}

/*! Scatter one peer's deduplicated field values into the local FFT slab (distinct offsets within one peer list). */
static void pm_nonperiodic_scatter_into_slab(d_fftw_real *grid, const d_fftw_real *data,
                                             const large_array_offset *globalindex, int n)
{
  const large_array_offset base = first_slab_of_task[ThisTask] * GRID * ((large_array_offset) GRID2);
  const int threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threaded)
#endif
  for(int k = 0; k < n; k++) {grid[globalindex[k] - base] += data[k];}
}

/*! Gather one peer's requested mesh cells from the local FFT slab into `dst`. */
static void pm_nonperiodic_gather_from_slab(fftw_real *dst, const fftw_real *grid,
                                            const large_array_offset *globalindex, int n)
{
  const large_array_offset base = first_slab_of_task[ThisTask] * GRID * ((large_array_offset) GRID2);
  const int threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threaded)
#endif
  for(int k = 0; k < n; k++) {dst[k] = grid[globalindex[k] - base];}
}

/*! CIC mass assignment of particles in `part[0..num_on_grid)` (8 consecutive entries per particle;
 *  `mysort_pmnonperiodic` sorts `part_sortindex`, leaving `part[]` in particle order). */
static void pm_nonperiodic_cic_bin(int grnr, double to_slab_fac, d_fftw_real *field,
                                   long num_field_points, long num_on_grid)
{
  const long npart_grid = num_on_grid / 8;
  const int zero_threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) num_field_points);
  const int bin_threaded = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) npart_grid);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(zero_threaded)
#endif
  for(long k = 0; k < num_field_points; k++) {field[k] = 0;}

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(bin_threaded)
#endif
  for(long p = 0; p < npart_grid; p++)
    {
      const long k = 8 * p;
      const int pindex = (part[k].partindex >> 3);
      if(P[pindex].GravitatingMass() <= 0) {continue;}
      const long slab_x = (long) (to_slab_fac * (P[pindex].Pos[0] - All.Corner[grnr][0]));
      const long slab_y = (long) (to_slab_fac * (P[pindex].Pos[1] - All.Corner[grnr][1]));
      const long slab_z = (long) (to_slab_fac * (P[pindex].Pos[2] - All.Corner[grnr][2]));
      const double dx = to_slab_fac * (P[pindex].Pos[0] - All.Corner[grnr][0]) - slab_x;
      const double dy = to_slab_fac * (P[pindex].Pos[1] - All.Corner[grnr][1]) - slab_y;
      const double dz = to_slab_fac * (P[pindex].Pos[2] - All.Corner[grnr][2]) - slab_z;
      const double m = P[pindex].GravitatingMass();
      const double term[8] = {
        m * (1.0 - dx) * (1.0 - dy) * (1.0 - dz), m * (1.0 - dx) * (1.0 - dy) * dz,
        m * (1.0 - dx) * dy * (1.0 - dz),         m * (1.0 - dx) * dy * dz,
        m * (dx) * (1.0 - dy) * (1.0 - dz),       m * (dx) * (1.0 - dy) * dz,
        m * (dx) * dy * (1.0 - dz),               m * (dx) * dy * dz
      };
      if(bin_threaded)
        {
          for(int c = 0; c < 8; c++)
            {
#ifdef _OPENMP
#pragma omp atomic
#endif
              field[part[k + c].localindex] += term[c];
            }
        }
      else
        {
          for(int c = 0; c < 8; c++) {field[part[k + c].localindex] += term[c];}
        }
    }
}

/*! CIC interpolation of `field` at particle `i = part[k].partindex >> 3` using its 8 corners `part[k..k+7]`. */
static inline double pm_nonperiodic_cic_readout_entry(long k, int i, int grnr, double to_slab_fac,
                                                      const fftw_real *field)
{
  const long slab_x = (long) (to_slab_fac * (P[i].Pos[0] - All.Corner[grnr][0]));
  const long slab_y = (long) (to_slab_fac * (P[i].Pos[1] - All.Corner[grnr][1]));
  const long slab_z = (long) (to_slab_fac * (P[i].Pos[2] - All.Corner[grnr][2]));
  const double dx = to_slab_fac * (P[i].Pos[0] - All.Corner[grnr][0]) - slab_x;
  const double dy = to_slab_fac * (P[i].Pos[1] - All.Corner[grnr][1]) - slab_y;
  const double dz = to_slab_fac * (P[i].Pos[2] - All.Corner[grnr][2]) - slab_z;
  return +field[part[k + 0].localindex] * (1.0 - dx) * (1.0 - dy) * (1.0 - dz)
         + field[part[k + 1].localindex] * (1.0 - dx) * (1.0 - dy) * dz
         + field[part[k + 2].localindex] * (1.0 - dx) * dy * (1.0 - dz)
         + field[part[k + 3].localindex] * (1.0 - dx) * dy * dz
         + field[part[k + 4].localindex] * (dx) * (1.0 - dy) * (1.0 - dz)
         + field[part[k + 5].localindex] * (dx) * (1.0 - dy) * dz
         + field[part[k + 6].localindex] * (dx) * dy * (1.0 - dz)
         + field[part[k + 7].localindex] * (dx) * dy * dz;
}

#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
/*! Compute all 6 finite-difference tidal tensor components from the non-periodic potential
 *  currently in `rhogrid`, reusing `part[]` and `localfield_*`.
 *  Dimension order {5, 4, 3, 2, 0, 1} evaluates dim=2 and dim=0 consecutively while `rhogrid`
 *  is in transposeA layout, keeping transpose transitions minimal across the 6 components. */
static void pm_nonperiodic_eval_tidal_diff_from_potential(int grnr, int phase, double fac, double to_slab_fac,
                                                          long num_on_grid,
                                                          large_array_offset *localfield_globalindex,
                                                          int *localfield_count,
                                                          int *localfield_offset,
                                                          int *localfield_recv,
                                                          fftw_real *localfield_data)
{
#ifndef DM_SCALARFIELD_SCREENING
  (void)phase;
#endif
  MPI_Status status;
  const int dim_order[6] = {5, 4, 3, 2, 0, 1};
  const long xx_lo = (slabstart_x > 2) ? (long) slabstart_x : 2;
  const long xx_hi = ((slabstart_x + nslab_x) < (GRID / 2 - 2)) ? (long) (slabstart_x + nslab_x) : (long) (GRID / 2 - 2);
  const long long stencil_work = (xx_hi > xx_lo) ? (long long) (xx_hi - xx_lo) * (GRID / 2 - 4) * (GRID / 2 - 4) : 0;
  const int stencil_threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, stencil_work);
  const long npart_grid = num_on_grid / 8;
  const int readout_threaded = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) npart_grid);
  const double grid_inv_size = (double) GRID / All.TotalMeshSize[grnr];
  const double diag_prefac = -2.0 * grid_inv_size * fac;
  const double offdiag_prefac = -0.5 * fac * grid_inv_size;

  for(int di = 0; di < 6; di++)
    {
      const int dim = dim_order[di];
      if(dim == 2)
        pm_nonperiodic_transposeA(rhogrid, tidal_workspace);
      if(dim == 1)
        {
          pm_nonperiodic_transposeB(rhogrid, tidal_workspace);
          pm_nonperiodic_transposeAz(rhogrid, tidal_workspace);
        }

      if(xx_hi > xx_lo)
        {
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(stencil_threaded)
#endif
          for(long xx = xx_lo; xx < xx_hi; xx++)
            for(long y = 2; y < GRID / 2 - 2; y++)
              {
                const long x = xx - slabstart_x;
                const long yl = y - 1, yr = y + 1;
                if(dim == 0)
                  {
                    const size_t base_y  = (size_t) (GRID / 2) * (x + y * nslab_x);
                    const size_t base_yl = (size_t) (GRID / 2) * (x + yl * nslab_x);
                    const size_t base_yr = (size_t) (GRID / 2) * (x + yr * nslab_x);
                    for(long z = 2; z < GRID / 2 - 2; z++)
                      forcegrid[base_y + z] = diag_prefac * (rhogrid[base_yl + z] + rhogrid[base_yr + z] - 2.0 * rhogrid[base_y + z]);
                  }
                else if(dim == 1)
                  {
                    for(long z = 2; z < GRID / 2 - 2; z++)
                      {
                        const long zl = z - 1, zr = z + 1;
                        forcegrid[(size_t) nslab_x * (y + z * (GRID / 2)) + x] =
                          offdiag_prefac *
                          (rhogrid[(size_t) nslab_x * (yl + zl * (GRID / 2)) + x] +
                           rhogrid[(size_t) nslab_x * (yr + zr * (GRID / 2)) + x] -
                           rhogrid[(size_t) nslab_x * (yl + zr * (GRID / 2)) + x] -
                           rhogrid[(size_t) nslab_x * (yr + zl * (GRID / 2)) + x]);
                      }
                  }
                else if(dim == 2)
                  {
                    const size_t base_y  = (size_t) (GRID / 2) * (x + y * nslab_x);
                    const size_t base_yl = (size_t) (GRID / 2) * (x + yl * nslab_x);
                    const size_t base_yr = (size_t) (GRID / 2) * (x + yr * nslab_x);
                    for(long z = 2; z < GRID / 2 - 2; z++)
                      {
                        const long zl = z - 1, zr = z + 1;
                        forcegrid[base_y + z] =
                          offdiag_prefac *
                          (rhogrid[base_yl + zl] + rhogrid[base_yr + zr] -
                           rhogrid[base_yl + zr] - rhogrid[base_yr + zl]);
                      }
                  }
                else if(dim == 3)
                  {
                    const size_t base_y  = (size_t) GRID2 * ((size_t) GRID * x + y);
                    const size_t base_yl = (size_t) GRID2 * ((size_t) GRID * x + yl);
                    const size_t base_yr = (size_t) GRID2 * ((size_t) GRID * x + yr);
                    for(long z = 2; z < GRID / 2 - 2; z++)
                      forcegrid[base_y + z] = diag_prefac * (rhogrid[base_yl + z] + rhogrid[base_yr + z] - 2.0 * rhogrid[base_y + z]);
                  }
                else if(dim == 4)
                  {
                    const size_t base_y  = (size_t) GRID2 * (y  + (size_t) x * GRID);
                    const size_t base_yl = (size_t) GRID2 * (yl + (size_t) x * GRID);
                    const size_t base_yr = (size_t) GRID2 * (yr + (size_t) x * GRID);
                    for(long z = 2; z < GRID / 2 - 2; z++)
                      {
                        const long zl = z - 1, zr = z + 1;
                        forcegrid[base_y + z] =
                          offdiag_prefac *
                          (rhogrid[base_yl + zl] + rhogrid[base_yr + zr] -
                           rhogrid[base_yl + zr] - rhogrid[base_yr + zl]);
                      }
                  }
                else if(dim == 5)
                  {
                    const size_t base_y = (size_t) GRID2 * ((size_t) GRID * x + y);
                    for(long z = 2; z < GRID / 2 - 2; z++)
                      forcegrid[base_y + z] = diag_prefac * (rhogrid[base_y + z - 1] + rhogrid[base_y + z + 1] - 2.0 * rhogrid[base_y + z]);
                  }
              }
        }

      if((dim == 0) || (dim == 2))
        pm_nonperiodic_transposeB(forcegrid, tidal_workspace);
      if(dim == 1)
        pm_nonperiodic_transposeBz(forcegrid, tidal_workspace);

      /* send the tidal components to the right processors */
      for(int level = 0; level < (1 << PTask); level++)
        {
          const int recvTask = ThisTask ^ level;
          if(recvTask < NTask)
            {
              fftw_real *import_data;
              large_array_offset *import_globalindex;
              if(level > 0)
                {
                  import_data = (fftw_real *) mymalloc("import_data", localfield_recv[recvTask] * sizeof(fftw_real));
                  import_globalindex = (large_array_offset *) mymalloc("import_globalindex",
                                       localfield_recv[recvTask] * sizeof(large_array_offset));
                  if(localfield_count[recvTask] > 0 || localfield_recv[recvTask] > 0)
                    {
                      MPI_Sendrecv(localfield_globalindex + localfield_offset[recvTask],
                                   localfield_count[recvTask] * sizeof(large_array_offset), MPI_BYTE,
                                   recvTask, TAG_NONPERIOD_C, import_globalindex,
                                   localfield_recv[recvTask] * sizeof(large_array_offset), MPI_BYTE,
                                   recvTask, TAG_NONPERIOD_C, MPI_COMM_WORLD, &status);
                    }
                }
              else
                {
                  import_data = localfield_data + localfield_offset[ThisTask];
                  import_globalindex = localfield_globalindex + localfield_offset[ThisTask];
                }

              pm_nonperiodic_gather_from_slab(import_data, forcegrid, import_globalindex, localfield_recv[recvTask]);

              if(level > 0)
                {
                  MPI_Sendrecv(import_data,
                               localfield_recv[recvTask] * sizeof(fftw_real), MPI_BYTE,
                               recvTask, TAG_NONPERIOD_A,
                               localfield_data + localfield_offset[recvTask],
                               localfield_count[recvTask] * sizeof(fftw_real), MPI_BYTE,
                               recvTask, TAG_NONPERIOD_A, MPI_COMM_WORLD, &status);
                  myfree(import_globalindex);
                  myfree(import_data);
                }
            }
        }

      /* read out tidal components: each p in [0, num_on_grid/8) owns a distinct particle i */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(readout_threaded)
#endif
      for(long p = 0; p < npart_grid; p++)
        {
          const long k = 8 * p;
          const int i = (part[k].partindex >> 3);
#ifdef DM_SCALARFIELD_SCREENING
          if(phase == 1 && P[i].Type == 0) {continue;}
#endif
#ifdef PM_PLACEHIGHRESREGION
          if(grnr == 1 && !pmforce_is_particle_high_res(P[i].Type, P[i].Pos)) {continue;}
#endif
          const double acc_dim = pm_nonperiodic_cic_readout_entry(k, i, grnr, to_slab_fac, localfield_data);
          switch(dim)
            {
            case 0: P[i].tidal_tensorpsPM[0][0] += acc_dim; break;
            case 1: P[i].tidal_tensorpsPM[0][1] += acc_dim; break;
            case 2: P[i].tidal_tensorpsPM[0][2] += acc_dim; break;
            case 3: P[i].tidal_tensorpsPM[1][1] += acc_dim; break;
            case 4: P[i].tidal_tensorpsPM[1][2] += acc_dim; break;
            case 5: P[i].tidal_tensorpsPM[2][2] += acc_dim; break;
            default: break;
            }
        }
    }
}
#endif /* COMPUTE_TIDAL_TENSOR_IN_GRAVTREE */



/*! Memory this module will want from the arena, worked out before the arena exists so that it can
 *  be sized to hold it. The real allocations are still checked when they happen, against the true
 *  grid size the FFT library reports; this is only an estimate made early, and errs high.
 *
 *  Split the same way as the periodic case, but the mesh is GRIDBOOST times finer and more of it
 *  is permanent: the convolution kernels are built once at setup and used for the rest of the run,
 *  one per region that has one, doubled again when screening is compiled in.
 */
void pm_nonperiodic_estimated_arena_bytes(long long npart_per_rank, size_t *held_always, size_t *held_per_force)
{
  long long slabs = ((long long) GRID + (long long) NTask - 1) / (long long) NTask;
  if(slabs < 1) {slabs = 1;}
  long long gridcells = slabs * (long long) GRID * 2 * ((long long) GRID / 2 + 1);
  size_t grid_bytes = (size_t) gridcells * sizeof(d_fftw_real);

  int n_permanent_grids = 1;             /* rhogrid */
#if !defined(BOX_PERIODIC)
  n_permanent_grids += 1;                /* kernel[0] */
#ifdef DM_SCALARFIELD_SCREENING
  n_permanent_grids += 1;                /* kernel_scalarfield[0] */
#endif
#endif
#if defined(PM_PLACEHIGHRESREGION)
  n_permanent_grids += 1;                /* kernel[1] */
#ifdef DM_SCALARFIELD_SCREENING
  n_permanent_grids += 1;                /* kernel_scalarfield[1] */
#endif
#endif

  if(npart_per_rank < 0) {npart_per_rank = 0;}

  *held_always = (size_t) n_permanent_grids * grid_bytes + (size_t) NTask * 2 * sizeof(ptrdiff_t);

  *held_per_force = grid_bytes           /* forcegrid */
                  + (size_t) (8 * npart_per_rank) * (sizeof(struct part_slab_data) + sizeof(int))
                  + (size_t) (8 * npart_per_rank) * (sizeof(large_array_offset) + sizeof(d_fftw_real))
                  + (size_t) NTask * (size_t) NTask * sizeof(int)
                  + (size_t) NTask * sizeof(int);
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
  *held_per_force += grid_bytes;         /* tidal_workspace */
#endif
}


/*! This function determines the particle extension of all particles, and for
 *  those types selected with PM_PLACEHIGHRESREGION if this is used, and then
 *  determines the boundaries of the non-periodic FFT-mesh that can be placed
 *  on this region. Note that a sufficient buffer region at the rim of the
 *  occupied part of the mesh needs to be reserved in order to allow a correct
 *  finite differencing using a 4-point formula. In addition, to allow
 *  non-periodic boundaries, the actual FFT mesh used is twice as large in
 *  each dimension compared with PMGRID.
 */
void pm_init_regionsize(void)
{
  double meshinner[2], xmin[2][3], xmax[2][3];
  int i, j;

  /* find enclosing rectangle */

  for(j = 0; j < 3; j++)
    {
      xmin[0][j] = xmin[1][j] = 1.0e36;
      xmax[0][j] = xmax[1][j] = -1.0e36;
    }

  for(i = 0; i < NumPart; i++)
    for(j = 0; j < 3; j++)
      {
	if(P[i].Pos[j] > xmax[0][j])
	  xmax[0][j] = P[i].Pos[j];
	if(P[i].Pos[j] < xmin[0][j])
	  xmin[0][j] = P[i].Pos[j];

#ifdef PM_PLACEHIGHRESREGION
	if(((1 << P[i].Type) & (PM_PLACEHIGHRESREGION)))
	  {
	    if(P[i].Pos[j] > xmax[1][j])
	      xmax[1][j] = P[i].Pos[j];
	    if(P[i].Pos[j] < xmin[1][j])
	      xmin[1][j] = P[i].Pos[j];
	  }
#endif
      }

  MPI_Allreduce(xmin, All.Xmintot, 6, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(xmax, All.Xmaxtot, 6, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

  for(j = 0; j < 2; j++)
    {
      All.TotalMeshSize[j] = All.Xmaxtot[j][0] - All.Xmintot[j][0];
      All.TotalMeshSize[j] = DMAX(All.TotalMeshSize[j], All.Xmaxtot[j][1] - All.Xmintot[j][1]);
      All.TotalMeshSize[j] = DMAX(All.TotalMeshSize[j], All.Xmaxtot[j][2] - All.Xmintot[j][2]);
      All.TotalMeshSize[j] *= 1.1; /* hard-coded expansion of PMGRID region as simulation evolves */

      /* symmetrize the box onto the center */
      for(i = 0; i < 3; i++)
	{
	  All.Xmintot[j][i] = (All.Xmintot[j][i] + All.Xmaxtot[j][i]) / 2 - All.TotalMeshSize[j] / 2;
	  All.Xmaxtot[j][i] = All.Xmintot[j][i] + All.TotalMeshSize[j];
	}
    }

  /* this will produce enough room for zero-padding and buffer region to
     allow finite differencing of the potential  */

  for(j = 0; j < 2; j++)
    {
      meshinner[j] = All.TotalMeshSize[j];
      All.TotalMeshSize[j] *= 2.001 * (GRID) / ((double) (GRID - 2 - 8));
    }

  /* move lower left corner by two cells to allow finite differencing of the potential by a 4-point function */

  for(j = 0; j < 2; j++)
    for(i = 0; i < 3; i++)
      {
	All.Corner[j][i] = All.Xmintot[j][i] - 2.0005 * All.TotalMeshSize[j] / GRID;
	All.UpperCorner[j][i] = All.Corner[j][i] + (GRID / 2 - 1) * (All.TotalMeshSize[j] / GRID);
      }


#ifndef BOX_PERIODIC
  All.Asmth[0] = PM_ASMTH * All.TotalMeshSize[0] / GRID;
  All.Rcut[0] = PM_RCUT * All.Asmth[0];
#endif

#ifdef PM_PLACEHIGHRESREGION
  All.Asmth[1] = PM_ASMTH * All.TotalMeshSize[1] / GRID;
  All.Rcut[1] = PM_RCUT * All.Asmth[1];
#endif

#ifdef PM_PLACEHIGHRESREGION
  if(2 * All.TotalMeshSize[1] / GRID < All.Rcut[0])
    {
      All.TotalMeshSize[1] = 2 * (meshinner[1] + 2 * All.Rcut[0]) * (GRID) / ((double) (GRID - 2));

      for(i = 0; i < 3; i++)
	{
	  All.Corner[1][i] = All.Xmintot[1][i] - 1.0001 * All.Rcut[0];
	  All.UpperCorner[1][i] = All.Corner[1][i] + (GRID / 2 - 1) * (All.TotalMeshSize[1] / GRID);
	}

      if(2 * All.TotalMeshSize[1] / GRID > All.Rcut[0])
	{
	  All.TotalMeshSize[1] = 2 * (meshinner[1] + 2 * All.Rcut[0]) * (GRID) / ((double) (GRID - 10));

	  for(i = 0; i < 3; i++)
	    {
	      All.Corner[1][i] = All.Xmintot[1][i] - 1.0001 * (All.Rcut[0] + 2 * All.TotalMeshSize[1] / GRID);
	      All.UpperCorner[1][i] = All.Corner[1][i] + (GRID / 2 - 1) * (All.TotalMeshSize[1] / GRID);
	    }
	}

      All.Asmth[1] = PM_ASMTH * All.TotalMeshSize[1] / GRID;
      All.Rcut[1] = PM_RCUT * All.Asmth[1];
    }
#endif

  if(ThisTask == 0)
    {
#ifndef BOX_PERIODIC
      printf("Allowed region for isolated PM mesh (coarse):\n");
      printf("(%g|%g|%g)  -> (%g|%g|%g)   ext=%g  totmeshsize=%g  meshsize=%g\n\n",
	     All.Xmintot[0][0], All.Xmintot[0][1], All.Xmintot[0][2],
	     All.Xmaxtot[0][0], All.Xmaxtot[0][1], All.Xmaxtot[0][2], meshinner[0], All.TotalMeshSize[0],
	     All.TotalMeshSize[0] / GRID);
#endif
#ifdef PM_PLACEHIGHRESREGION
      printf("Allowed region for isolated PM mesh (high-res):\n");
      printf("(%g|%g|%g)  -> (%g|%g|%g)   ext=%g  totmeshsize=%g  meshsize=%g\n\n",
	     All.Xmintot[1][0], All.Xmintot[1][1], All.Xmintot[1][2],
	     All.Xmaxtot[1][0], All.Xmaxtot[1][1], All.Xmaxtot[1][2],
	     meshinner[1], All.TotalMeshSize[1], All.TotalMeshSize[1] / GRID);
#endif
    }

}

/*! Initialization of the non-periodic PM routines. The plan-files for FFTW
 *  are created. Finally, the routine to set-up the non-periodic Greens
 *  function is called.
 */
void pm_init_nonperiodic(void)
{
  int i, slab_to_task_local[GRID];
  double bytes_tot = 0;
  size_t bytes;
  // define MPI_TYPE_PTRDIFF */
  if (sizeof(ptrdiff_t) == sizeof(long long)) {
    MPI_TYPE_PTRDIFF = MPI_LONG_LONG; 
  } else if (sizeof(ptrdiff_t) == sizeof(long)) {
    MPI_TYPE_PTRDIFF = MPI_LONG; 
  } else if (sizeof(ptrdiff_t) == sizeof(int)) {
    MPI_TYPE_PTRDIFF = MPI_INT; 
  }

  /* get local data size and allocate */
  fftsize = fftw_mpi_local_size_3d_transposed(GRID, GRID, GRID2, MPI_COMM_WORLD,
	  &nslab_x, &slabstart_x, &nslab_y, &slabstart_y);

  for(i = 0; i < GRID; i++)
    slab_to_task_local[i] = 0;

  for(i = 0; i < nslab_x; i++)
    slab_to_task_local[slabstart_x + i] = ThisTask;

  MPI_Allreduce(slab_to_task_local, slab_to_task, GRID, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

  slabs_per_task = (ptrdiff_t *) mymalloc("slabs_per_task", NTask * sizeof(ptrdiff_t));
  MPI_Allgather(&nslab_x, 1, MPI_TYPE_PTRDIFF, slabs_per_task, 1, MPI_TYPE_PTRDIFF, MPI_COMM_WORLD);

  first_slab_of_task = (ptrdiff_t *) mymalloc("first_slab_of_task", NTask * sizeof(ptrdiff_t));
  MPI_Allgather(&slabstart_x, 1, MPI_TYPE_PTRDIFF, first_slab_of_task, 1, MPI_TYPE_PTRDIFF, MPI_COMM_WORLD);

  MPI_Allreduce(&fftsize, &maxfftsize, 1, MPI_TYPE_PTRDIFF, MPI_MAX, MPI_COMM_WORLD);

  /* Caller-side collective OOM preflight (graceful, no MPI_Abort) for the FFT buffers allocated
   * below. fftsize/maxfftsize come from the collective fftw_mpi_local_size + Allreduce above, so
   * this is an all-rank symmetric boundary: check the kernel/scalarfield/rhogrid arena fits on
   * EVERY rank before the mymalloc + FFTW-plan deref. On failure, request a soft controlled-stop and
   * drain immediately. Scope is only the FFT buffers that follow (slabs_per_task/first_slab_of_task
   * above are tiny NTask arrays). The local if(!ptr) backstops below stay as belt-and-suspenders. */
  {
    size_t pm_kern_need   = 0;
    int    pm_kern_blocks = 0;
#if !defined(BOX_PERIODIC)
    pm_kern_need   += gizmo_mymalloc_rounded_size(fftsize * sizeof(fftw_real));   /* kernel[0] */
    pm_kern_blocks += 1;
#ifdef DM_SCALARFIELD_SCREENING
    pm_kern_need   += gizmo_mymalloc_rounded_size(fftsize * sizeof(fftw_real));   /* kernel_scalarfield[0] */
    pm_kern_blocks += 1;
#endif
#endif
#if defined(PM_PLACEHIGHRESREGION)
    pm_kern_need   += gizmo_mymalloc_rounded_size(fftsize * sizeof(fftw_real));   /* kernel[1] */
    pm_kern_blocks += 1;
#ifdef DM_SCALARFIELD_SCREENING
    pm_kern_need   += gizmo_mymalloc_rounded_size(fftsize * sizeof(fftw_real));   /* kernel_scalarfield[1] */
    pm_kern_blocks += 1;
#endif
#endif
    pm_kern_need   += gizmo_mymalloc_rounded_size(maxfftsize * sizeof(d_fftw_real)); /* rhogrid */
    pm_kern_blocks += 1;
    if(!gizmo_alloc_fits_all_ranks(pm_kern_need, pm_kern_blocks))
      {
        char pm_oom[512];
        snprintf(pm_oom, sizeof(pm_oom),
                 "pm_init_nonperiodic: FFT kernel/rhogrid arena preflight failed (OOM): total rounded=%g MB, blocks=%d",
                 (double) pm_kern_need / (1024.0 * 1024.0), pm_kern_blocks);
        gizmo_request_controlled_stop(90000092, pm_oom, __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("pm_init_nonperiodic:kernels");
        return;
      }
  }


  /* now allocate memory to hold the FFT fields */

#if !defined(BOX_PERIODIC)
  if(!(kernel[0] = (fftw_real *) mymalloc("kernel[0]", bytes = fftsize * sizeof(fftw_real))))
    {
      printf("failed to allocate memory for `FFT-kernel[0]' (%g MB).\n", bytes / (1024.0 * 1024.0));
      endrun(1);
    }
  bytes_tot += bytes;
  fft_of_kernel[0] = (fftw_complex *) kernel[0];

  fft_forward_kernel0_plan = fftw_mpi_plan_dft_r2c_3d(GRID, GRID, GRID, kernel[0], fft_of_kernel[0],
	  MPI_COMM_WORLD, FFTW_ESTIMATE | FFTW_MPI_TRANSPOSED_OUT); 

#ifdef DM_SCALARFIELD_SCREENING
  if(!
     (kernel_scalarfield[0] =
      (fftw_real *) mymalloc("kernel_scalarfield[0]", bytes = fftsize * sizeof(fftw_real))))
    {
      printf("failed to allocate memory for `FFT-kernel_scalarfield[0]' (%g MB).\n",
	     bytes / (1024.0 * 1024.0));
      endrun(1);
    }
  bytes_tot += bytes;
  fft_of_kernel_scalarfield[0] = (fftw_complex *) kernel_scalarfield[0];

  fft_forward_kernel_scalarfield0_plan = fftw_mpi_plan_dft_r2c_3d(GRID, GRID, GRID,
	  kernel_scalarfield[0], fft_of_kernel_scalarfield[0], 
	  MPI_COMM_WORLD, FFTW_ESTIMATE | FFTW_MPI_TRANSPOSED_OUT); 

#endif
#endif

#if defined(PM_PLACEHIGHRESREGION)
  if(!(kernel[1] = (fftw_real *) mymalloc("kernel[1]", bytes = fftsize * sizeof(fftw_real))))
    {
      printf("failed to allocate memory for `FFT-kernel[1]' (%g MB).\n", bytes / (1024.0 * 1024.0));
      endrun(1);
    }
  bytes_tot += bytes;
  fft_of_kernel[1] = (fftw_complex *) kernel[1];

  fft_forward_kernel1_plan = fftw_mpi_plan_dft_r2c_3d(GRID, GRID, GRID, kernel[1], fft_of_kernel[1],
	  MPI_COMM_WORLD, FFTW_ESTIMATE | FFTW_MPI_TRANSPOSED_OUT); 
 
#ifdef DM_SCALARFIELD_SCREENING
  if(!
     (kernel_scalarfield[1] =
      (fftw_real *) mymalloc("kernel_scalarfield[1]", bytes = fftsize * sizeof(fftw_real))))
    {
      printf("failed to allocate memory for `FFT-kernel_scalarfield[1]' (%g MB).\n",
	     bytes / (1024.0 * 1024.0));
      endrun(1);
    }
  bytes_tot += bytes;
  fft_of_kernel_scalarfield[1] = (fftw_complex *) kernel_scalarfield[1];

  fft_forward_kernel_scalarfield1_plan = fftw_mpi_plan_dft_r2c_3d(GRID, GRID, GRID,
	  kernel_scalarfield[1], fft_of_kernel_scalarfield[1], 
	  MPI_COMM_WORLD, FFTW_ESTIMATE | FFTW_MPI_TRANSPOSED_OUT); 

#endif
#endif

  if(!(rhogrid = (fftw_real *) mymalloc("rhogrid", bytes = maxfftsize * sizeof(d_fftw_real))))
    {
      printf("failed to allocate memory for `FFT-rhogrid' (%g MB).\n", bytes / (1024.0 * 1024.0));
      endrun(1);
    }
  bytes_tot += bytes;

  if(ThisTask == 0)
    printf("Allocated %g MByte for FFT kernel(s) and rhogrid.\n", bytes_tot / (1024.0 * 1024.0));

  fft_of_rhogrid = (fftw_complex *) rhogrid;

  fft_forward_plan = fftw_mpi_plan_dft_r2c_3d(GRID, GRID, GRID, rhogrid, fft_of_rhogrid, 
	  MPI_COMM_WORLD, FFTW_ESTIMATE | FFTW_MPI_TRANSPOSED_OUT); 

  fft_inverse_plan = fftw_mpi_plan_dft_c2r_3d(GRID, GRID, GRID, fft_of_rhogrid, rhogrid, 
	  MPI_COMM_WORLD, FFTW_ESTIMATE | FFTW_MPI_TRANSPOSED_IN); 

}


/*! This function allocates the workspace needed for the non-periodic FFT
 *  algorithm. Three fields are used, one for the density/potential fields,
 *  one to hold the force field obtained by finite differencing, and finally
 *  an additional workspace which is used both in the parallel FFT itself, and
 *  as a buffer for the communication algorithm.
 */
void pm_init_nonperiodic_allocate(void)
{
  double bytes_tot = 0;
  size_t bytes;

  /* Caller-side collective OOM preflight (graceful, no MPI_Abort), mirroring pm_init_periodic_allocate.
   * Called from the inherently-collective pmforce_nonperiodic FFT path, so this is all-rank symmetric:
   * check the whole per-force PM arena fits the FreeBytes + block table on EVERY rank before any
   * mymalloc + FFTW-plan deref. On failure, request a soft controlled-stop and drain immediately. The
   * local if(!ptr) backstops below stay as belt-and-suspenders. */
  {
    size_t b_forcegrid  = maxfftsize * sizeof(d_fftw_real);
    size_t b_part       = (size_t) 8 * NumPart * sizeof(struct part_slab_data);
    size_t b_sortindex  = (size_t) 8 * NumPart * sizeof(int);
    size_t pm_arena_need = gizmo_mymalloc_rounded_size(b_forcegrid)
                         + gizmo_mymalloc_rounded_size(b_part)
                         + gizmo_mymalloc_rounded_size(b_sortindex);
    int    pm_arena_blocks = 3;
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
    size_t b_tidal      = maxfftsize * sizeof(d_fftw_real);
    pm_arena_need      += gizmo_mymalloc_rounded_size(b_tidal);
    pm_arena_blocks    += 1;
#endif
    if(!gizmo_alloc_fits_all_ranks(pm_arena_need, pm_arena_blocks))
      {
        char pm_oom[512];
        snprintf(pm_oom, sizeof(pm_oom),
                 "pm_init_nonperiodic_allocate: PM per-force arena preflight failed (OOM): "
                 "forcegrid=%g MB, part=%g MB, part_sortindex=%g MB"
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                 ", tidal_workspace=%g MB"
#endif
                 ", total rounded=%g MB, blocks=%d",
                 b_forcegrid / (1024.0 * 1024.0), b_part / (1024.0 * 1024.0), b_sortindex / (1024.0 * 1024.0),
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                 b_tidal / (1024.0 * 1024.0),
#endif
                 (double) pm_arena_need / (1024.0 * 1024.0), pm_arena_blocks);
        gizmo_request_controlled_stop(90000093, pm_oom, __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("pm_init_nonperiodic_allocate");
        return;
      }
  }

  if(!(forcegrid = (fftw_real *) mymalloc("forcegrid", bytes = maxfftsize * sizeof(d_fftw_real))))
    {
      printf("failed to allocate memory for `FFT-forcegrid' (%g MB).\n", bytes / (1024.0 * 1024.0));
      endrun(1);
    }
  bytes_tot += bytes;

  if(!
     (part = (struct part_slab_data *) mymalloc("part", bytes = 8 * NumPart * sizeof(struct part_slab_data))))
    {
      printf("failed to allocate memory for `part' (%g MB).\n", bytes / (1024.0 * 1024.0));
      endrun(1);
    }
  bytes_tot += bytes;

  if(!(part_sortindex = (int *) mymalloc("part_sortindex", bytes = 8 * NumPart * sizeof(int))))
    {
      printf("failed to allocate memory for `part_sortindex' (%g MB).\n", bytes / (1024.0 * 1024.0));
      endrun(1);
    }
  bytes_tot += bytes;

#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
  if(!(tidal_workspace = (fftw_real *) mymalloc("tidal_workspace", bytes = maxfftsize * sizeof(d_fftw_real))))
    {
      printf("failed to allocate memory for `FFT-tidal_workspace' (%g MB).\n", bytes / (1024.0 * 1024.0));
      endrun(1);
    }
#endif

  if(ThisTask == 0)
    printf(" ..using %g MByte for non-periodic FFT computation. (presently allocated %g MB)\n",
	   bytes_tot / (1024.0 * 1024.0), AllocatedBytes / (1024.0 * 1024.0));

  workspace = forcegrid;

  d_rhogrid = (d_fftw_real *) rhogrid;
  d_forcegrid = (d_fftw_real *) forcegrid;
  d_workspace = (d_fftw_real *) workspace;
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
  d_tidal_workspace = (d_fftw_real *) tidal_workspace;
#endif
}


/*! This function frees the memory allocated for the non-periodic FFT
 *  computation. (With the exception of the Greens function(s), which are kept
 *  statically in memory for the next force computation.)
 */
void pm_init_nonperiodic_free(void)
{
  /* deallocate memory */
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
  myfree(tidal_workspace);
#endif
  myfree(part_sortindex);
  myfree(part);
  myfree(forcegrid);
}


/*! This function sets-up the Greens function for the non-periodic potential
 *  in real space, and then converts it to Fourier space by means of a FFT.
 */
void pm_setup_nonperiodic_kernel(void)
{
  long i, j, k, x, y, z, ip;
  double xx, yy, zz, r, u, fac;
  double kx, ky, kz, k2, fx, fy, fz, ff;

#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
  pm_nonperiodic_potential_valid_grnr = -1;
#endif

  if(ThisTask == 0)
    printf("Setting up non-periodic PM kernel (GRID=%d)  presently allocated=%g MB).\n", (int) GRID,
	   AllocatedBytes / (1024.0 * 1024.0));

  /* now set up kernel and its Fourier transform */

  pm_init_nonperiodic_allocate();

#if !defined(BOX_PERIODIC)
    for(i = 0; i < fftsize; i++) {kernel[0][i] = 0;}	/* clear local density field */
#ifdef DM_SCALARFIELD_SCREENING
    for(i = 0; i < fftsize; i++) {kernel_scalarfield[0][i] = 0;}	/* clear local density field */
#endif

  for(i = slabstart_x; i < (slabstart_x + nslab_x); i++)
    for(j = 0; j < GRID; j++)
      for(k = 0; k < GRID; k++)
	{
	  xx = ((double) i) / GRID;
	  yy = ((double) j) / GRID;
	  zz = ((double) k) / GRID;

	  if(xx >= 0.5) {xx -= 1.0;}
	  if(yy >= 0.5) {yy -= 1.0;}
	  if(zz >= 0.5) {zz -= 1.0;}

	  r = sqrt(xx * xx + yy * yy + zz * zz);
	  u = 0.5 * r / (((double) PM_ASMTH) / GRID);
	  fac = 1 - erfc(u);

	  if(r > 0)
	    {kernel[0][GRID * GRID2 * (i - slabstart_x) + GRID2 * j + k] = -fac / r;}
	  else
	    {kernel[0][GRID * GRID2 * (i - slabstart_x) + GRID2 * j + k] = -1 / (sqrt(M_PI) * (((double) PM_ASMTH) / GRID));}
#ifdef DM_SCALARFIELD_SCREENING
	  if(r > 0)
	    {kernel_scalarfield[0][GRID * GRID2 * (i - slabstart_x) + GRID2 * j + k] = -fac * All.ScalarBeta * exp(-r / All.ScalarScreeningLength) / r;}
	  else
	    {kernel_scalarfield[0][GRID * GRID2 * (i - slabstart_x) + GRID2 * j + k] = -1 / (sqrt(M_PI) * (((double) PM_ASMTH) / GRID));}
#endif
	}

  /* do the forward transform of the kernel */
  fftw_execute(fft_forward_kernel0_plan);
#ifdef DM_SCALARFIELD_SCREENING
  fftw_execute(fft_forward_kernel_scalarfield0_plan); 
#endif
#endif


#if defined(PM_PLACEHIGHRESREGION)
  for(i = 0; i < fftsize; i++)	/* clear local density field */
    kernel[1][i] = 0;
#ifdef DM_SCALARFIELD_SCREENING
  for(i = 0; i < fftsize; i++)	/* clear local density field */
    kernel_scalarfield[1][i] = 0;
#endif
  for(i = slabstart_x; i < (slabstart_x + nslab_x); i++)
    for(j = 0; j < GRID; j++)
      for(k = 0; k < GRID; k++)
	{
	  xx = ((double) i) / GRID;
	  yy = ((double) j) / GRID;
	  zz = ((double) k) / GRID;

	  if(xx >= 0.5)
	    xx -= 1.0;
	  if(yy >= 0.5)
	    yy -= 1.0;
	  if(zz >= 0.5)
	    zz -= 1.0;

	  r = sqrt(xx * xx + yy * yy + zz * zz);

	  u = 0.5 * r / (((double) PM_ASMTH) / GRID);

	  fac = erfc(u * All.Asmth[1] / All.Asmth[0]) - erfc(u);

	  if(r > 0)
	    kernel[1][GRID * GRID2 * (i - slabstart_x) + GRID2 * j + k] = -fac / r;
	  else
	    {
	      fac = 1 - All.Asmth[1] / All.Asmth[0];
	      kernel[1][GRID * GRID2 * (i - slabstart_x) + GRID2 * j + k] =
		-fac / (sqrt(M_PI) * (((double) PM_ASMTH) / GRID));
	    }
#ifdef DM_SCALARFIELD_SCREENING
	  if(r > 0)
	    kernel_scalarfield[1][GRID * GRID2 * (i - slabstart_x) + GRID2 * j + k] =
	      -fac * All.ScalarBeta * exp(-r / All.ScalarScreeningLength) / r;
	  else
	    {
	      fac = 1 - All.Asmth[1] / All.Asmth[0];
	      kernel_scalarfield[1][GRID * GRID2 * (i - slabstart_x) + GRID2 * j + k] =
		-fac / (sqrt(M_PI) * (((double) PM_ASMTH) / GRID));
	    }
#endif
	}

  report_memory_usage(&HighMark_pmnonperiodic, "PM_NONPERIODIC_SETUP");

  /* do the forward transform of the kernel */
  fftw_execute(fft_forward_kernel1_plan);
#ifdef DM_SCALARFIELD_SCREENING
  fftw_execute(fft_forward_kernel_scalarfield1_plan); 
#endif
#endif

  /* deconvolve the Greens function twice with the CIC kernel */

  for(y = slabstart_y; y < slabstart_y + nslab_y; y++)
    for(x = 0; x < GRID; x++)
      for(z = 0; z < GRID / 2 + 1; z++)
	{
	  if(x > GRID / 2)
	    kx = x - GRID;
	  else
	    kx = x;
	  if(y > GRID / 2)
	    ky = y - GRID;
	  else
	    ky = y;
	  if(z > GRID / 2)
	    kz = z - GRID;
	  else
	    kz = z;

	  k2 = kx * kx + ky * ky + kz * kz;

	  if(k2 > 0)
	    {
	      fx = fy = fz = 1;
	      if(kx != 0)
		{
		  fx = (M_PI * kx) / GRID;
		  fx = sin(fx) / fx;
		}
	      if(ky != 0)
		{
		  fy = (M_PI * ky) / GRID;
		  fy = sin(fy) / fy;
		}
	      if(kz != 0)
		{
		  fz = (M_PI * kz) / GRID;
		  fz = sin(fz) / fz;
		}
	      ff = 1 / (fx * fy * fz);
	      ff = ff * ff * ff * ff;

	      ip = GRID * (GRID / 2 + 1) * (y - slabstart_y) + (GRID / 2 + 1) * x + z;
#if !defined(BOX_PERIODIC)
	      cmplx_re(fft_of_kernel[0][ip]) *= ff;
	      cmplx_im(fft_of_kernel[0][ip]) *= ff;
#ifdef DM_SCALARFIELD_SCREENING
	      cmplx_re(fft_of_kernel_scalarfield[0][ip]) *= ff;
	      cmplx_im(fft_of_kernel_scalarfield[0][ip]) *= ff;
#endif
#endif
#if defined(PM_PLACEHIGHRESREGION)
	      cmplx_re(fft_of_kernel[1][ip]) *= ff;
	      cmplx_im(fft_of_kernel[1][ip]) *= ff;
#ifdef DM_SCALARFIELD_SCREENING
	      cmplx_re(fft_of_kernel_scalarfield[1][ip]) *= ff;
	      cmplx_im(fft_of_kernel_scalarfield[1][ip]) *= ff;
#endif
#endif
	    }
	}
  /* end deconvolution */

  pm_init_nonperiodic_free();
}

/* pmforce_is_particle_high_res() moved verbatim to gravity/pm_highres_region.h (now device-callable,
 * shared with the gravity tree walks). */

/*! Calculates the long-range non-periodic forces using the PM method.  The
 *  potential is Gaussian filtered with Asmth, given in mesh-cell units. The
 *  potential is finite differenced using a 4-point finite differencing
 *  formula to obtain the force fields, which are then interpolated to the
 *  particle positions. We carry out a CIC charge assignment, and compute the
 *  potenial by Fourier transform methods. The CIC kernel is deconvolved.
 */
static int pmforce_nonperiodic_impl(int grnr, int with_tidal)
{
  double fac, to_slab_fac;
  long i, j, level, recvTask, flag, flagsum;
  long dim;
  long xx, yy, zz;
  long slab_x, slab_y, slab_z;
  long slab_xx, slab_yy, slab_zz;
  long num_on_grid, num_field_points;
  int *localfield_count, *localfield_first, *localfield_offset, *localfield_recv;
  large_array_offset offset, *localfield_globalindex, *import_globalindex;
  d_fftw_real *localfield_d_data, *import_d_data;
  fftw_real *localfield_data, *import_data;
  MPI_Status status;
#if !defined(COMPUTE_TIDAL_TENSOR_IN_GRAVTREE) || defined(DM_SCALARFIELD_SCREENING)
  (void)with_tidal;
#endif

#ifdef DM_SCALARFIELD_SCREENING
  int phase; double kscreening2;
  kscreening2 = pow(All.BoxSize / All.ScalarScreeningLength / (2 * M_PI), 2);
#endif

#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
  pm_nonperiodic_potential_valid_grnr = -1;
#endif

  if(ThisTask == 0) {printf("Starting non-periodic PM calculation (grid=%d , presently allocated=%g MB).\n", grnr, AllocatedBytes / (1024.0 * 1024.0));}
  fac = All.G / pow(All.TotalMeshSize[grnr], 4) * pow(All.TotalMeshSize[grnr] / GRID, 3);	/* to get potential */
  fac *= 1 / (2 * All.TotalMeshSize[grnr] / GRID);	/* for finite differencing */

  to_slab_fac = GRID / All.TotalMeshSize[grnr];


  /* first, check whether all particles lie in the allowed region */

  for(i = 0, flag = 0; i < NumPart; i++)
    {
#ifdef PM_PLACEHIGHRESREGION
      if(grnr == 0 || (grnr == 1 && pmforce_is_particle_high_res(P[i].Type, P[i].Pos)))
#endif
	{
	  for(j = 0; j < 3; j++)
	    {
	      if(P[i].Pos[j] < All.Xmintot[grnr][j] || P[i].Pos[j] > All.Xmaxtot[grnr][j])
		{
		  if(flag == 0)
		    {
		      printf
			("Particle Id=%llu on task=%d with coordinates (%g|%g|%g) lies outside PM mesh.\nStopping\n",
			 (unsigned long long) P[i].ID, ThisTask, P[i].Pos[0], P[i].Pos[1], P[i].Pos[2]);
		      fflush(stdout);
		    }
		  flag++;
		  break;
		}
	    }
	}
    }

  MPI_Allreduce(&flag, &flagsum, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  if(flagsum > 0)
    {
      if(ThisTask == 0)
	{
	  printf("In total %ld particles were outside allowed range.\n", flagsum);
	  fflush(stdout);
	}
      return 1;			/* error - need to return because particles were outside allowed range */
    }

  pm_init_nonperiodic_allocate();

#ifdef DM_SCALARFIELD_SCREENING
  for(phase = 0; phase < 2; phase++)
    {
#endif


      /* determine the cells each particles accesses, and how many particles lie on the grid patch */
      for(i = 0, num_on_grid = 0; i < NumPart; i++)
	{
#ifdef DM_SCALARFIELD_SCREENING
	  if(phase == 1)
	    if(P[i].Type == 0)	/* don't bin baryonic mass in this phase */
	      continue;
#endif
	  if(P[i].Pos[0] < All.Corner[grnr][0] || P[i].Pos[0] >= All.UpperCorner[grnr][0])
	    continue;
	  if(P[i].Pos[1] < All.Corner[grnr][1] || P[i].Pos[1] >= All.UpperCorner[grnr][1])
	    continue;
	  if(P[i].Pos[2] < All.Corner[grnr][2] || P[i].Pos[2] >= All.UpperCorner[grnr][2])
	    continue;

	  slab_x = (int) (to_slab_fac * (P[i].Pos[0] - All.Corner[grnr][0]));
	  slab_y = (int) (to_slab_fac * (P[i].Pos[1] - All.Corner[grnr][1]));
	  slab_z = (int) (to_slab_fac * (P[i].Pos[2] - All.Corner[grnr][2]));

	  for(xx = 0; xx < 2; xx++)
	    for(yy = 0; yy < 2; yy++)
	      for(zz = 0; zz < 2; zz++)
		{
		  slab_xx = slab_x + xx;
		  slab_yy = slab_y + yy;
		  slab_zz = slab_z + zz;

		  offset = ((large_array_offset) GRID2) * (GRID * slab_xx + slab_yy) + slab_zz;

		  part[num_on_grid].partindex = (i << 3) + (xx << 2) + (yy << 1) + zz;
		  part[num_on_grid].globalindex = offset;
		  part_sortindex[num_on_grid] = num_on_grid;
		  num_on_grid++;
		}
	}

      /* note: num_on_grid can be up to 8 times larger than the particle number,  
         but num_field_points will generally be much smaller */

      /* bring the part-field into the order of the accessed cells. This allow the removal of duplicates */
      mysort_pmnonperiodic(part_sortindex, num_on_grid, sizeof(int), pm_nonperiodic_compare_sortindex);

      /* determine the number of unique field points */
      num_field_points = pm_nonperiodic_count_field_points(num_on_grid);

      /* allocate the local field */
      localfield_globalindex =
	(large_array_offset *) mymalloc("localfield_globalindex",
					num_field_points * sizeof(large_array_offset));
      localfield_d_data =
	(d_fftw_real *) mymalloc("localfield_d_data", num_field_points * sizeof(d_fftw_real));
      localfield_data = (fftw_real *) localfield_d_data;
      localfield_first = (int *) mymalloc("localfield_first", NTask * sizeof(int));
      localfield_count = (int *) mymalloc("localfield_count", NTask * sizeof(int));
      localfield_offset = (int *) mymalloc("localfield_offset", NTask * sizeof(int));
      localfield_recv = (int *) mymalloc("localfield_recv", NTask * sizeof(int));   /* what each rank sends this one */



      /* establish the cross link between the part[] array and the local list of 
         mesh points. Also, count on which CPU how many of the needed field points are stored */
      num_field_points = pm_nonperiodic_link_field_points(num_on_grid, localfield_globalindex, localfield_first, localfield_count);


      for(i = 1, localfield_offset[0] = 0; i < NTask; i++)
	localfield_offset[i] = localfield_offset[i - 1] + localfield_count[i - 1];


      /* now bin the local particle data onto the mesh list (OpenMP atomic when large) */
      pm_nonperiodic_cic_bin(grnr, to_slab_fac, localfield_d_data, num_field_points, num_on_grid);

      /* clear local FFT-mesh density field */
      pm_nonperiodic_zero(d_rhogrid, fftsize);

      /* exchange data and add contributions to the local mesh-path */

      MPI_Alltoall(localfield_count, 1, MPI_INT, localfield_recv, 1, MPI_INT, MPI_COMM_WORLD);

      for(level = 0; level < (1 << PTask); level++)	/* note: for level=0, target is the same task */
	{
	  recvTask = ThisTask ^ level;

	  if(recvTask < NTask)
	    {
	      if(level > 0)
		{
		  import_d_data =
		    (d_fftw_real *) mymalloc("import_d_data", localfield_recv[recvTask] *
					     sizeof(d_fftw_real));
		  import_globalindex =
		    (large_array_offset *) mymalloc("import_globalindex",
						    localfield_recv[recvTask] * sizeof(large_array_offset));

		  if(localfield_count[recvTask] > 0
		     || localfield_recv[recvTask] > 0)
		    {
		      MPI_Sendrecv(localfield_d_data + localfield_offset[recvTask],
				   localfield_count[recvTask] * sizeof(d_fftw_real),
				   MPI_BYTE, recvTask, TAG_NONPERIOD_A, import_d_data,
				   localfield_recv[recvTask] * sizeof(d_fftw_real),
				   MPI_BYTE, recvTask, TAG_NONPERIOD_A, MPI_COMM_WORLD, &status);

		      MPI_Sendrecv(localfield_globalindex + localfield_offset[recvTask],
				   localfield_count[recvTask] * sizeof(large_array_offset),
				   MPI_BYTE, recvTask, TAG_NONPERIOD_B, import_globalindex,
				   localfield_recv[recvTask] * sizeof(large_array_offset),
				   MPI_BYTE, recvTask, TAG_NONPERIOD_B, MPI_COMM_WORLD, &status);
		    }
		}
	      else
		{
		  import_d_data = localfield_d_data + localfield_offset[ThisTask];
		  import_globalindex = localfield_globalindex + localfield_offset[ThisTask];
		}

	      pm_nonperiodic_scatter_into_slab(d_rhogrid, import_d_data, import_globalindex, localfield_recv[recvTask]);

	      if(level > 0)
		{
		  myfree(import_globalindex);
		  myfree(import_d_data);
		}
	    }
	}

      report_memory_usage(&HighMark_pmnonperiodic, "PM_NONPERIODIC");

      /* Do the FFT of the density field */
      fftw_execute(fft_forward_plan);

      /* multiply with the Fourier transform of the Green's function (kernel) */
      {
	const long long kspace_work = (long long) nslab_y * (long long) GRID * (long long) (GRID / 2 + 1);
	const int kspace_threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, kspace_work);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(kspace_threaded)
#endif
	for(long y = 0; y < (long) nslab_y; y++)
	  for(long x = 0; x < GRID; x++)
	    {
	      const size_t row_base = (size_t) GRID * (GRID / 2 + 1) * y + (size_t) (GRID / 2 + 1) * x;
	      for(long z = 0; z < GRID / 2 + 1; z++)
		{
		  const size_t ip = row_base + z;
		  double re, im;
#ifdef DM_SCALARFIELD_SCREENING
		  if(phase == 1)
		    {
		      re = cmplx_re(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel_scalarfield[grnr][ip]) -
		           cmplx_im(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel_scalarfield[grnr][ip]);
		      im = cmplx_re(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel_scalarfield[grnr][ip]) +
		           cmplx_im(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel_scalarfield[grnr][ip]);
		    }
		  else
#endif
		    {
		      re = cmplx_re(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel[grnr][ip]) -
		           cmplx_im(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel[grnr][ip]);
		      im = cmplx_re(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel[grnr][ip]) +
		           cmplx_im(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel[grnr][ip]);
		    }
		  cmplx_re(fft_of_rhogrid[ip]) = re;
		  cmplx_im(fft_of_rhogrid[ip]) = im;
		}
	    }
      }

      /* get the potential by inverse FFT */
      fftw_execute(fft_inverse_plan);

      /* Now rhogrid holds the potential */

#ifdef EVALPOTENTIAL		/* get the potential if desired */

      /* send the potential components to the right processors */

      for(level = 0; level < (1 << PTask); level++)	/* note: for level=0, target is the same task */
	{
	  recvTask = ThisTask ^ level;

	  if(recvTask < NTask)
	    {
	      if(level > 0)
		{
		  import_data =
		    (fftw_real *) mymalloc("import_data",
					   localfield_recv[recvTask] * sizeof(fftw_real));
		  import_globalindex =
		    (large_array_offset *) mymalloc("import_globalindex",
						    localfield_recv[recvTask] * sizeof(large_array_offset));

		  if(localfield_count[recvTask] > 0
		     || localfield_recv[recvTask] > 0)
		    {
		      MPI_Sendrecv(localfield_globalindex + localfield_offset[recvTask],
				   localfield_count[recvTask] * sizeof(large_array_offset),
				   MPI_BYTE, recvTask, TAG_NONPERIOD_C, import_globalindex,
				   localfield_recv[recvTask] * sizeof(large_array_offset),
				   MPI_BYTE, recvTask, TAG_NONPERIOD_C, MPI_COMM_WORLD, &status);
		    }
		}
	      else
		{
		  import_data = localfield_data + localfield_offset[ThisTask];
		  import_globalindex = localfield_globalindex + localfield_offset[ThisTask];
		}

	      pm_nonperiodic_gather_from_slab(import_data, rhogrid, import_globalindex, localfield_recv[recvTask]);

	      if(level > 0)
		{
		  MPI_Sendrecv(import_data,
			       localfield_recv[recvTask] * sizeof(fftw_real), MPI_BYTE,
			       recvTask, TAG_NONPERIOD_A,
			       localfield_data + localfield_offset[recvTask],
			       localfield_count[recvTask] * sizeof(fftw_real), MPI_BYTE,
			       recvTask, TAG_NONPERIOD_A, MPI_COMM_WORLD, &status);

		  myfree(import_globalindex);
		  myfree(import_data);
		}
	    }
	}

      /* read out the potential values which all have been assembled in localfield_data */
      {
	const long npart_grid = num_on_grid / 8;
	const double pot_fac = fac * (2.0 * All.TotalMeshSize[grnr] / GRID);
	const int pot_threaded = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) npart_grid);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(pot_threaded)
#endif
	for(long p = 0; p < npart_grid; p++)
	  {
	    const long k = 8 * p;
	    const int pid = (part[k].partindex >> 3);
#ifdef DM_SCALARFIELD_SCREENING
	    if(phase == 1 && P[pid].Type == 0) {continue;}
#endif
#ifdef PM_PLACEHIGHRESREGION
	    if(grnr == 1 && !pmforce_is_particle_high_res(P[pid].Type, P[pid].Pos)) {continue;}
#endif
	    P[pid].PM_Potential += pm_nonperiodic_cic_readout_entry(k, pid, grnr, to_slab_fac, localfield_data) * pot_fac;
	  }
      }
#endif


      /* get the force components by finite differencing the potential for each dimension, 
         and send back the results to the right CPUs */
      {
	const long xx_lo = (slabstart_x > 2) ? (long) slabstart_x : 2;
	const long xx_hi = ((slabstart_x + nslab_x) < (GRID / 2 - 2)) ? (long) (slabstart_x + nslab_x) : (long) (GRID / 2 - 2);
	const long long stencil_work = (xx_hi > xx_lo) ? (long long) (xx_hi - xx_lo) * (GRID / 2 - 4) * (GRID / 2 - 4) : 0;
	const int stencil_threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, stencil_work);
	const long npart_grid = num_on_grid / 8;
	const int readout_threaded = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) npart_grid);

	for(dim = 2; dim >= 0; dim--)	/* Calculate each component of the force. */
	  {			/* we do the x component last, because for differencing the potential in the x-direction, we need to contruct the transpose */
	    if(dim == 0)
	      {
#if defined(COMPUTE_TIDAL_TENSOR_IN_GRAVTREE) && !defined(DM_SCALARFIELD_SCREENING)
		pm_nonperiodic_copy_grid(tidal_workspace, rhogrid, maxfftsize);
#endif
		pm_nonperiodic_transposeA(rhogrid, forcegrid);	/* compute the transpose of the potential field */
	      }

	    if(xx_hi > xx_lo)
	      {
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(stencil_threaded)
#endif
		for(long xx_i = xx_lo; xx_i < xx_hi; xx_i++)
		  for(long y = 2; y < GRID / 2 - 2; y++)
		    {
		      const long x = xx_i - slabstart_x;
		      if(dim == 0)
			{
			  const size_t base_y   = (size_t) (GRID / 2) * (x + y * nslab_x);
			  const size_t base_yl  = (size_t) (GRID / 2) * (x + (y - 1) * nslab_x);
			  const size_t base_yr  = (size_t) (GRID / 2) * (x + (y + 1) * nslab_x);
			  const size_t base_yll = (size_t) (GRID / 2) * (x + (y - 2) * nslab_x);
			  const size_t base_yrr = (size_t) (GRID / 2) * (x + (y + 2) * nslab_x);
			  for(long z = 2; z < GRID / 2 - 2; z++)
			    forcegrid[base_y + z] = fac * ((4.0 / 3.0) * (rhogrid[base_yl + z] - rhogrid[base_yr + z]) -
			                                   (1.0 / 6.0) * (rhogrid[base_yll + z] - rhogrid[base_yrr + z]));
			}
		      else if(dim == 1)
			{
			  const size_t base_y   = (size_t) GRID2 * ((size_t) GRID * x + y);
			  const size_t base_yl  = (size_t) GRID2 * ((size_t) GRID * x + (y - 1));
			  const size_t base_yr  = (size_t) GRID2 * ((size_t) GRID * x + (y + 1));
			  const size_t base_yll = (size_t) GRID2 * ((size_t) GRID * x + (y - 2));
			  const size_t base_yrr = (size_t) GRID2 * ((size_t) GRID * x + (y + 2));
			  for(long z = 2; z < GRID / 2 - 2; z++)
			    forcegrid[base_y + z] = fac * ((4.0 / 3.0) * (rhogrid[base_yl + z] - rhogrid[base_yr + z]) -
			                                   (1.0 / 6.0) * (rhogrid[base_yll + z] - rhogrid[base_yrr + z]));
			}
		      else
			{
			  const size_t base_y = (size_t) GRID2 * ((size_t) GRID * x + y);
			  for(long z = 2; z < GRID / 2 - 2; z++)
			    forcegrid[base_y + z] = fac * ((4.0 / 3.0) * (rhogrid[base_y + z - 1] - rhogrid[base_y + z + 1]) -
			                                   (1.0 / 6.0) * (rhogrid[base_y + z - 2] - rhogrid[base_y + z + 2]));
			}
		    }
	      }

	    if(dim == 0)
	      {
		pm_nonperiodic_transposeB(forcegrid, rhogrid);	/* compute the transpose of the potential field */
#if defined(COMPUTE_TIDAL_TENSOR_IN_GRAVTREE) && !defined(DM_SCALARFIELD_SCREENING)
		pm_nonperiodic_copy_grid(rhogrid, tidal_workspace, maxfftsize);
		pm_nonperiodic_potential_valid_grnr = grnr;
#endif
	      }

	    /* send the force components to the right processors */

	    for(level = 0; level < (1 << PTask); level++)	/* note: for level=0, target is the same task */
	      {
		recvTask = ThisTask ^ level;

		if(recvTask < NTask)
		  {
		    if(level > 0)
		      {
			import_data =
			  (fftw_real *) mymalloc("import_data", localfield_recv[recvTask] *
						 sizeof(fftw_real));
			import_globalindex =
			  (large_array_offset *) mymalloc("import_globalindex",
							  localfield_recv[recvTask] *
							  sizeof(large_array_offset));

			if(localfield_count[recvTask] > 0
			   || localfield_recv[recvTask] > 0)
			  {
			    MPI_Sendrecv(localfield_globalindex + localfield_offset[recvTask],
					 localfield_count[recvTask] * sizeof(large_array_offset), MPI_BYTE,
					 recvTask, TAG_NONPERIOD_C, import_globalindex,
					 localfield_recv[recvTask] * sizeof(large_array_offset), MPI_BYTE,
					 recvTask, TAG_NONPERIOD_C, MPI_COMM_WORLD, &status);
			  }
		      }
		    else
		      {
			import_data = localfield_data + localfield_offset[ThisTask];
			import_globalindex = localfield_globalindex + localfield_offset[ThisTask];
		      }

		    pm_nonperiodic_gather_from_slab(import_data, forcegrid, import_globalindex, localfield_recv[recvTask]);

		    if(level > 0)
		      {
			MPI_Sendrecv(import_data,
				     localfield_recv[recvTask] * sizeof(fftw_real), MPI_BYTE,
				     recvTask, TAG_NONPERIOD_A,
				     localfield_data + localfield_offset[recvTask],
				     localfield_count[recvTask] * sizeof(fftw_real), MPI_BYTE,
				     recvTask, TAG_NONPERIOD_A, MPI_COMM_WORLD, &status);

			myfree(import_globalindex);
			myfree(import_data);
		      }
		  }
	      }

	    /* read out the forces, which all have been assembled in localfield_data */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(readout_threaded)
#endif
	    for(long p = 0; p < npart_grid; p++)
	      {
		const long k = 8 * p;
		const int pid = (part[k].partindex >> 3);
#ifdef DM_SCALARFIELD_SCREENING
		if(phase == 1 && P[pid].Type == 0) {continue;}
#endif
#ifdef PM_PLACEHIGHRESREGION
		if(grnr == 1 && !pmforce_is_particle_high_res(P[pid].Type, P[pid].Pos)) {continue;}
#endif
		P[pid].GravPM[dim] += pm_nonperiodic_cic_readout_entry(k, pid, grnr, to_slab_fac, localfield_data);
	      }
	  }
      }

#if defined(COMPUTE_TIDAL_TENSOR_IN_GRAVTREE) && !defined(DM_SCALARFIELD_SCREENING)
      if(with_tidal)
	{
	  pm_nonperiodic_potential_valid_grnr = -1;
	  if(ThisTask == 0)
	    printf("Starting non-periodic PM-TIDAL calculation (grid=%d, fused with force).\n", grnr);
	  pm_nonperiodic_eval_tidal_diff_from_potential(grnr, 0, fac, to_slab_fac, num_on_grid,
	                                                localfield_globalindex, localfield_count,
	                                                localfield_offset, localfield_recv, localfield_data);
	  if(ThisTask == 0)
	    printf(" ..done PM-TIDAL.\n");
	}
#endif

      /* free locallist */
      myfree(localfield_recv);
      myfree(localfield_offset);
      myfree(localfield_count);
      myfree(localfield_first);
      myfree(localfield_d_data);
      myfree(localfield_globalindex);
#ifdef DM_SCALARFIELD_SCREENING
    }
#endif

  pm_init_nonperiodic_free();

  if(ThisTask == 0)
    printf(" ..done PM.\n");

  return 0;
}

int pmforce_nonperiodic(int grnr)
{
  return pmforce_nonperiodic_impl(grnr, 0);
}

#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
int pmforce_nonperiodic_with_tidal(int grnr)
{
#ifndef DM_SCALARFIELD_SCREENING
  return pmforce_nonperiodic_impl(grnr, 1);
#else
  int rc = pmforce_nonperiodic(grnr);
  if(rc == 0) {pmtidaltensor_nonperiodic_diff(grnr);}
  return rc;
#endif
}
#endif


/* The unit a transpose trades in: one row of GRID/2 values.  Counting rows rather than bytes keeps every count far inside MPI's int
   even where the byte count would not be (e.g. PMGRID 1024 on two ranks).  Made once per transpose and reused for every peer. */
static MPI_Datatype pm_nonperiodic_transpose_row_type(void)
{
  MPI_Datatype row;
  MPI_Type_contiguous((int) ((GRID / 2) * sizeof(fftw_real)), MPI_BYTE, &row);
  MPI_Type_commit(&row);
  return row;
}

/* One transpose trade with task: nslab_x x slabs_per_task[task] rows each way, from and to the block that starts at task's first slab. */
static void pm_nonperiodic_transpose_trade(fftw_real *send, fftw_real *recv, int task, MPI_Datatype row)
{
  const ptrdiff_t offset = (ptrdiff_t) (GRID / 2) * first_slab_of_task[task] * nslab_x;
  const int rows = (int) (nslab_x * slabs_per_task[task]);
  MPI_Sendrecv(send + offset, rows, row, task, TAG_KEY, recv + offset, rows, row, task, TAG_KEY, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

void pm_nonperiodic_transposeA(fftw_real * field, fftw_real * scratch)
{
  if(nslab_x == 0) {return;}   /* no slab here: every partner skips this rank too, and there is nothing to pack or unpack */
  const long long work = (long long) nslab_x * (long long) GRID * (long long) (GRID / 2);
  const int threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, work);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(threaded)
#endif
  for(int task = 0; task < NTask; task++)
    for(int x = 0; x < (int) nslab_x; x++)
      for(int y = (int) first_slab_of_task[task]; y < (int) (first_slab_of_task[task] + slabs_per_task[task]); y++)
	for(int z = 0; z < GRID / 2; z++)
	  {
	    scratch[(size_t) (GRID / 2) * ((size_t) first_slab_of_task[task] * nslab_x +
				(size_t) x * slabs_per_task[task] + (y - first_slab_of_task[task])) + z] =
	      field[(size_t) GRID2 * ((size_t) GRID * x + y) + z];
	  }

  MPI_Datatype row = pm_nonperiodic_transpose_row_type();
  int ngrp;
  for(ngrp = 0; ngrp < (1 << PTask); ngrp++)
    {
      int task = ThisTask ^ ngrp;

      if(task < NTask && (task == ThisTask || slabs_per_task[task] > 0))   /* a pair trades (slabs here) x (slabs there) rows each way, so nothing with a rank holding no slab; that rank skips the trade too */
	{
	  /* Self-send via MPI_Sendrecv would overflow int count for PMGRID >= 512
	   * single-rank (GRID/2 * nslab_x * slabs_per_task * sizeof(fftw_real) >= 2^31).
	   * Use memcpy for the self-send case (count promoted to size_t). */
	  if(task == ThisTask) {
	    memcpy(field + (size_t)(GRID / 2) * first_slab_of_task[task] * nslab_x,
		   scratch + (size_t)(GRID / 2) * first_slab_of_task[task] * nslab_x,
		   (size_t)(GRID / 2) * nslab_x * slabs_per_task[task] * sizeof(fftw_real));
	  } else {
	    pm_nonperiodic_transpose_trade(scratch, field, task, row);
	  }
	}
    }
  MPI_Type_free(&row);
}



void pm_nonperiodic_transposeB(fftw_real * field, fftw_real * scratch)
{
  if(nslab_x == 0) {return;}   /* no slab here: every partner skips this rank too, and there is nothing to pack or unpack */
  int task;
  MPI_Datatype row = pm_nonperiodic_transpose_row_type();
  int ngrp;
  for(ngrp = 0; ngrp < (1 << PTask); ngrp++)
    {
      task = ThisTask ^ ngrp;

      if(task < NTask && (task == ThisTask || slabs_per_task[task] > 0))   /* a pair trades (slabs here) x (slabs there) rows each way, so nothing with a rank holding no slab; that rank skips the trade too */
	{
	  /* Self-send: memcpy avoids int-count overflow for PMGRID >= 512 single-rank. */
	  if(task == ThisTask) {
	    memcpy(scratch + (size_t)(GRID / 2) * first_slab_of_task[task] * nslab_x,
		   field   + (size_t)(GRID / 2) * first_slab_of_task[task] * nslab_x,
		   (size_t)(GRID / 2) * nslab_x * slabs_per_task[task] * sizeof(fftw_real));
	  } else {
	    pm_nonperiodic_transpose_trade(field, scratch, task, row);
	  }
	}
    }
  MPI_Type_free(&row);

  const long long work = (long long) nslab_x * (long long) GRID * (long long) (GRID / 2);
  const int threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, work);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(threaded)
#endif
  for(int task = 0; task < NTask; task++)
    for(int x = 0; x < (int) nslab_x; x++)
      for(int y = (int) first_slab_of_task[task]; y < (int) (first_slab_of_task[task] + slabs_per_task[task]); y++)
	for(int z = 0; z < GRID / 2; z++)
	  {
	    field[(size_t) GRID2 * ((size_t) GRID * x + y) + z] =
	      scratch[(size_t) (GRID / 2) * ((size_t) first_slab_of_task[task] * nslab_x +
				  (size_t) x * slabs_per_task[task] + (y - first_slab_of_task[task])) + z];
	  }
}

#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
void pm_nonperiodic_transposeAz(fftw_real * field, fftw_real * scratch)
{
  if(nslab_x == 0) {return;}   /* no slab here: every partner skips this rank too, and there is nothing to pack or unpack */
  int uniform_slabs = 1;
  for(int t = 0; t < NTask; t++) {if(slabs_per_task[t] != nslab_x) {uniform_slabs = 0; break;}}
  const long long work = (long long) nslab_x * (long long) (GRID / 2) * (long long) GRID;
  const int threaded = uniform_slabs && gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, work);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(threaded)
#endif
  for(int task = 0; task < NTask; task++)
    for(int x = 0; x < (int) nslab_x; x++)
      for(int y = 0; y < GRID / 2; y++)
	for(int z = (int) first_slab_of_task[task]; z < (int) (first_slab_of_task[task] + slabs_per_task[task]); z++)
	  {
	    scratch[(size_t) nslab_x * ((size_t) first_slab_of_task[task] * (GRID / 2) +
			       (size_t) x * (GRID / 2) + y) + (z - first_slab_of_task[task])] =
	      field[(size_t) GRID2 * ((size_t) GRID * x + y) + z];
	  }

  MPI_Datatype row = pm_nonperiodic_transpose_row_type();
  int ngrp;
  for(ngrp = 0; ngrp < (1 << PTask); ngrp++)
    {
      int task = ThisTask ^ ngrp;

      if(task < NTask && (task == ThisTask || slabs_per_task[task] > 0))   /* a pair trades (slabs here) x (slabs there) rows each way, so nothing with a rank holding no slab; that rank skips the trade too */
	{
	  /* Self-send via MPI_Sendrecv would overflow int count for PMGRID >= 512
	   * single-rank (GRID/2 * nslab_x * slabs_per_task * sizeof(fftw_real) >= 2^31).
	   * Use memcpy for the self-send case (count promoted to size_t). */
	  if(task == ThisTask) {
	    memcpy(field + (size_t)(GRID / 2) * first_slab_of_task[task] * nslab_x,
		   scratch + (size_t)(GRID / 2) * first_slab_of_task[task] * nslab_x,
		   (size_t)(GRID / 2) * nslab_x * slabs_per_task[task] * sizeof(fftw_real));
	  } else {
	    pm_nonperiodic_transpose_trade(scratch, field, task, row);
	  }
	}
    }
  MPI_Type_free(&row);
}



void pm_nonperiodic_transposeBz(fftw_real * field, fftw_real * scratch)
{
  if(nslab_x == 0) {return;}   /* no slab here: every partner skips this rank too, and there is nothing to pack or unpack */
  int task;
  MPI_Datatype row = pm_nonperiodic_transpose_row_type();
  int ngrp;
  for(ngrp = 0; ngrp < (1 << PTask); ngrp++)
    {
      task = ThisTask ^ ngrp;

      if(task < NTask && (task == ThisTask || slabs_per_task[task] > 0))   /* a pair trades (slabs here) x (slabs there) rows each way, so nothing with a rank holding no slab; that rank skips the trade too */
	{
	  /* Self-send: memcpy avoids int-count overflow for PMGRID >= 512 single-rank. */
	  if(task == ThisTask) {
	    memcpy(scratch + (size_t)(GRID / 2) * first_slab_of_task[task] * nslab_x,
		   field   + (size_t)(GRID / 2) * first_slab_of_task[task] * nslab_x,
		   (size_t)(GRID / 2) * nslab_x * slabs_per_task[task] * sizeof(fftw_real));
	  } else {
	    pm_nonperiodic_transpose_trade(field, scratch, task, row);
	  }
	}
    }
  MPI_Type_free(&row);

  int uniform_slabs = 1;
  for(int t = 0; t < NTask; t++) {if(slabs_per_task[t] != nslab_x) {uniform_slabs = 0; break;}}
  const long long work = (long long) nslab_x * (long long) (GRID / 2) * (long long) GRID;
  const int threaded = uniform_slabs && gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, work);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(threaded)
#endif
  for(int task = 0; task < NTask; task++)
    for(int x = 0; x < (int) nslab_x; x++)
      for(int y = 0; y < GRID / 2; y++)
	for(int z = (int) first_slab_of_task[task]; z < (int) (first_slab_of_task[task] + slabs_per_task[task]); z++)
	  {
	    field[(size_t) GRID2 * ((size_t) GRID * x + y) + z] =
	      scratch[(size_t) nslab_x * ((size_t) first_slab_of_task[task] * (GRID / 2) +
				 (size_t) x * (GRID / 2) + y) + (z - first_slab_of_task[task])];
	  }
}

#endif

/* a full transpose */
/*
void pm_nonperiodic_transpose(fftw_real *field, fftw_real *scratch)
{
  MPI_Request *requests;
  int x, y, z, k, task;
  int nrequests = 0;


requests =  (MPI_Request *)  mymalloc("requests", 2 * NTask * sizeof(MPI_Request));

  for(task = 0; task < NTask; task++)
    for(x = 0; x < nslab_x; x++)
      for(y = first_slab_of_task[task]; y < first_slab_of_task[task] + slabs_per_task[task]; y++)
	for(z = 0; z < GRID2; z++)
	  {
	    scratch[GRID2 *  (first_slab_of_task[task] * nslab_x   +
			      x *  slabs_per_task[task] + (y - first_slab_of_task[task])) + z] = 
	      field[GRID2 * (GRID * x + y) + z];
	  }
  

  for(task = 0; task < NTask; task++)
    {
      MPI_Isend(scratch + GRID2 * first_slab_of_task[task] * nslab_x,
		GRID2 * nslab_x * slabs_per_task[task] * sizeof(fftw_real), 
		MPI_BYTE, task, TAG_KEY, MPI_COMM_WORLD,
		&requests[nrequests++]);

      MPI_Irecv(field + GRID2 * first_slab_of_task[task] * nslab_x,
		GRID2 * nslab_x * slabs_per_task[task] * sizeof(fftw_real), 
		MPI_BYTE, task, TAG_KEY, MPI_COMM_WORLD,
		&requests[nrequests++]);
    }


  MPI_Waitall(nrequests, requests, MPI_STATUSES_IGNORE);


  memcpy(scratch, field, GRID2*GRID*nslab_x *sizeof(fftw_real));

  for(x = 0; x < nslab_x; x++)
    for(y = 0; y < GRID; y++)
      for(z = 0; z < GRID; z++)
	{
	  field[GRID2 * (GRID * x + y) + z] =
	    scratch[GRID2 * (x + y * nslab_x) + z];
	}
  
  myfree(requests);
}
*/



/*! Calculates the long-range non-periodic potential using the PM method.  The
 *  potential is Gaussian filtered with Asmth, given in mesh-cell units.  We
 *  carry out a CIC charge assignment, and compute the potenial by Fourier
 *  transform methods. The CIC kernel is deconvolved.
 */
int pmpotential_nonperiodic(int grnr)
{
  double dx, dy, dz;
  double fac, to_slab_fac;
  double re, im, pot;
  long i, j, level, sendTask, recvTask, flag, flagsum;
  long x, y, z, ip, xx, yy, zz, pindex;
  long slab_x, slab_y, slab_z, slab_xx, slab_yy, slab_zz;
  long num_on_grid, num_field_points;
  int *localfield_count, *localfield_first, *localfield_offset, *localfield_recv;
  large_array_offset offset, *localfield_globalindex, *import_globalindex;
  d_fftw_real *localfield_d_data, *import_d_data;
  fftw_real *localfield_data, *import_data;
  MPI_Status status;

  if(ThisTask == 0)
    printf("Starting non-periodic PM-potential calculation (grid=%d , presently allocated=%g MB).\n", grnr,
	   AllocatedBytes / (1024.0 * 1024.0));

  fac = All.G / pow(All.TotalMeshSize[grnr], 4) * pow(All.TotalMeshSize[grnr] / GRID, 3);	/* to get potential */

  to_slab_fac = GRID / All.TotalMeshSize[grnr];


  /* first, check whether all particles lie in the allowed region */

  for(i = 0, flag = 0; i < NumPart; i++)
    {
#ifdef PM_PLACEHIGHRESREGION
      if(grnr == 0 || (grnr == 1 && pmforce_is_particle_high_res(P[i].Type, P[i].Pos)))
#endif
	{
	  for(j = 0; j < 3; j++)
	    {
	      if(P[i].Pos[j] < All.Xmintot[grnr][j] || P[i].Pos[j] > All.Xmaxtot[grnr][j])
		{
		  if(flag == 0)
		    {
		      printf
			("Particle Id=%llu on task=%d with coordinates (%g|%g|%g) lies outside PM mesh.\nStopping\n",
			 (unsigned long long) P[i].ID, ThisTask, P[i].Pos[0], P[i].Pos[1], P[i].Pos[2]);
		      fflush(stdout);
		    }
		  flag++;
		  break;
		}
	    }
	}
    }

  MPI_Allreduce(&flag, &flagsum, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  if(flagsum > 0)
    {
      if(ThisTask == 0)
	{
	  printf("In total %ld particles were outside allowed range.\n", flagsum);
	  fflush(stdout);
	}
      return 1;			/* error - need to return because particles were outside allowed range */
    }

  pm_init_nonperiodic_allocate();
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
  pm_nonperiodic_potential_valid_grnr = -1;
#endif

  /* determine the cells each particles accesses, and how many particles lie on the grid patch */
  for(i = 0, num_on_grid = 0; i < NumPart; i++)
    {
      if(P[i].Pos[0] < All.Corner[grnr][0] || P[i].Pos[0] >= All.UpperCorner[grnr][0])
	continue;
      if(P[i].Pos[1] < All.Corner[grnr][1] || P[i].Pos[1] >= All.UpperCorner[grnr][1])
	continue;
      if(P[i].Pos[2] < All.Corner[grnr][2] || P[i].Pos[2] >= All.UpperCorner[grnr][2])
	continue;

      slab_x = (int) (to_slab_fac * (P[i].Pos[0] - All.Corner[grnr][0]));
      slab_y = (int) (to_slab_fac * (P[i].Pos[1] - All.Corner[grnr][1]));
      slab_z = (int) (to_slab_fac * (P[i].Pos[2] - All.Corner[grnr][2]));

      for(xx = 0; xx < 2; xx++)
	for(yy = 0; yy < 2; yy++)
	  for(zz = 0; zz < 2; zz++)
	    {
	      slab_xx = slab_x + xx;
	      slab_yy = slab_y + yy;
	      slab_zz = slab_z + zz;

	      offset = GRID2 * (GRID * slab_xx + slab_yy) + slab_zz;

	      part[num_on_grid].partindex = (i << 3) + (xx << 2) + (yy << 1) + zz;
	      part[num_on_grid].globalindex = offset;
	      part_sortindex[num_on_grid] = num_on_grid;
	      num_on_grid++;
	    }
    }

  /* note: num_on_grid can be up to 8 times larger than the particle number,  
     but num_field_points will generally be much smaller */

  /* bring the part-field into the order of the accessed cells. This allow the removal of duplicates */
  mysort_pmnonperiodic(part_sortindex, num_on_grid, sizeof(int), pm_nonperiodic_compare_sortindex);

  /* determine the number of unique field points */
  num_field_points = pm_nonperiodic_count_field_points(num_on_grid);

  /* allocate the local field */
  localfield_globalindex =
    (large_array_offset *) mymalloc("localfield_globalindex", num_field_points * sizeof(large_array_offset));
  localfield_d_data = (d_fftw_real *) mymalloc("localfield_d_data", num_field_points * sizeof(d_fftw_real));
  localfield_data = (fftw_real *) localfield_d_data;
  localfield_first = (int *) mymalloc("localfield_first", NTask * sizeof(int));
  localfield_count = (int *) mymalloc("localfield_count", NTask * sizeof(int));
  localfield_offset = (int *) mymalloc("localfield_offset", NTask * sizeof(int));
  localfield_recv = (int *) mymalloc("localfield_recv", NTask * sizeof(int));   /* what each rank sends this one */



  /* establish the cross link between the part[] array and the local list of 
     mesh points. Also, count on which CPU how many of the needed field points are stored */
  num_field_points = pm_nonperiodic_link_field_points(num_on_grid, localfield_globalindex, localfield_first, localfield_count);


  for(i = 1, localfield_offset[0] = 0; i < NTask; i++)
    localfield_offset[i] = localfield_offset[i - 1] + localfield_count[i - 1];


  /* now bin the local particle data onto the mesh list */

  for(i = 0; i < num_field_points; i++)
    localfield_d_data[i] = 0;

  for(i = 0; i < num_on_grid; i += 8)
    {
      pindex = (part[i].partindex >> 3);
        if(P[pindex].GravitatingMass()<=0) continue;

      slab_x = (int) (to_slab_fac * (P[pindex].Pos[0] - All.Corner[grnr][0]));
      slab_y = (int) (to_slab_fac * (P[pindex].Pos[1] - All.Corner[grnr][1]));
      slab_z = (int) (to_slab_fac * (P[pindex].Pos[2] - All.Corner[grnr][2]));

      dx = to_slab_fac * (P[pindex].Pos[0] - All.Corner[grnr][0]) - slab_x;
      dy = to_slab_fac * (P[pindex].Pos[1] - All.Corner[grnr][1]) - slab_y;
      dz = to_slab_fac * (P[pindex].Pos[2] - All.Corner[grnr][2]) - slab_z;

      localfield_d_data[part[i + 0].localindex] += P[pindex].GravitatingMass() * (1.0 - dx) * (1.0 - dy) * (1.0 - dz);
      localfield_d_data[part[i + 1].localindex] += P[pindex].GravitatingMass() * (1.0 - dx) * (1.0 - dy) * dz;
      localfield_d_data[part[i + 2].localindex] += P[pindex].GravitatingMass() * (1.0 - dx) * dy * (1.0 - dz);
      localfield_d_data[part[i + 3].localindex] += P[pindex].GravitatingMass() * (1.0 - dx) * dy * dz;
      localfield_d_data[part[i + 4].localindex] += P[pindex].GravitatingMass() * (dx) * (1.0 - dy) * (1.0 - dz);
      localfield_d_data[part[i + 5].localindex] += P[pindex].GravitatingMass() * (dx) * (1.0 - dy) * dz;
      localfield_d_data[part[i + 6].localindex] += P[pindex].GravitatingMass() * (dx) * dy * (1.0 - dz);
      localfield_d_data[part[i + 7].localindex] += P[pindex].GravitatingMass() * (dx) * dy * dz;
    }


  /* clear local FFT-mesh density field */
  for(i = 0; i < fftsize; i++)
    d_rhogrid[i] = 0;

  /* exchange data and add contributions to the local mesh-path */

  MPI_Alltoall(localfield_count, 1, MPI_INT, localfield_recv, 1, MPI_INT, MPI_COMM_WORLD);

  for(level = 0; level < (1 << PTask); level++)	/* note: for level=0, target is the same task */
    {
      sendTask = ThisTask;
      recvTask = ThisTask ^ level;

      if(recvTask < NTask)
	{
	  if(level > 0)
	    {
	      import_d_data =
		(d_fftw_real *) mymalloc("import_d_data",
					 localfield_recv[recvTask] * sizeof(d_fftw_real));
	      import_globalindex =
		(large_array_offset *) mymalloc("import_globalindex",
						localfield_recv[recvTask] * sizeof(large_array_offset));

	      if(localfield_count[recvTask] > 0
		 || localfield_recv[recvTask] > 0)
		{
		  MPI_Sendrecv(localfield_d_data + localfield_offset[recvTask],
			       localfield_count[recvTask] * sizeof(d_fftw_real), MPI_BYTE,
			       recvTask, TAG_NONPERIOD_A,
			       import_d_data,
			       localfield_recv[recvTask] * sizeof(d_fftw_real), MPI_BYTE,
			       recvTask, TAG_NONPERIOD_A, MPI_COMM_WORLD, &status);

		  MPI_Sendrecv(localfield_globalindex + localfield_offset[recvTask],
			       localfield_count[recvTask] * sizeof(large_array_offset),
			       MPI_BYTE, recvTask, TAG_NONPERIOD_B, import_globalindex,
			       localfield_recv[recvTask] * sizeof(large_array_offset),
			       MPI_BYTE, recvTask, TAG_NONPERIOD_B, MPI_COMM_WORLD, &status);
		}
	    }
	  else
	    {
	      import_d_data = localfield_d_data + localfield_offset[ThisTask];
	      import_globalindex = localfield_globalindex + localfield_offset[ThisTask];
	    }

	  for(i = 0; i < localfield_recv[recvTask]; i++)
	    {
	      /* determine offset in local FFT slab */
	      offset =
		import_globalindex[i] - first_slab_of_task[ThisTask] * GRID * ((large_array_offset) GRID2);

	      d_rhogrid[offset] += import_d_data[i];
	    }

	  if(level > 0)
	    {
	      myfree(import_globalindex);
	      myfree(import_d_data);
	    }
	}
    }

  report_memory_usage(&HighMark_pmnonperiodic, "PM_NONPERIODIC_POTENTIAL");

  /* Do the FFT of the density field */
  fftw_execute(fft_forward_plan);

  /* multiply with the Fourier transform of the Green's function (kernel) */

  for(y = 0; y < nslab_y; y++)
    for(x = 0; x < GRID; x++)
      for(z = 0; z < GRID / 2 + 1; z++)
	{
	  ip = GRID * (GRID / 2 + 1) * y + (GRID / 2 + 1) * x + z;

	  re =
	    cmplx_re(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel[grnr][ip]) -
	    cmplx_im(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel[grnr][ip]);

	  im =
	    cmplx_re(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel[grnr][ip]) +
	    cmplx_im(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel[grnr][ip]);

	  cmplx_re(fft_of_rhogrid[ip]) = re;
	  cmplx_im(fft_of_rhogrid[ip]) = im;
	}

  /* get the potential by inverse FFT */
  fftw_execute(fft_inverse_plan);

  /* Now rhogrid holds the potential */

  /* send the potential components to the right processors */

  for(level = 0; level < (1 << PTask); level++)	/* note: for level=0, target is the same task */
    {
      sendTask = ThisTask;
      recvTask = ThisTask ^ level;

      if(recvTask < NTask)
	{
	  if(level > 0)
	    {
	      import_data =
		(fftw_real *) mymalloc("import_data",
				       localfield_recv[recvTask] * sizeof(fftw_real));
	      import_globalindex =
		(large_array_offset *) mymalloc("import_globalindex",
						localfield_recv[recvTask] * sizeof(large_array_offset));

	      if(localfield_count[recvTask] > 0
		 || localfield_recv[recvTask] > 0)
		{
		  MPI_Sendrecv(localfield_globalindex + localfield_offset[recvTask],
			       localfield_count[recvTask] * sizeof(large_array_offset),
			       MPI_BYTE, recvTask, TAG_NONPERIOD_C, import_globalindex,
			       localfield_recv[recvTask] * sizeof(large_array_offset),
			       MPI_BYTE, recvTask, TAG_NONPERIOD_C, MPI_COMM_WORLD, &status);
		}
	    }
	  else
	    {
	      import_data = localfield_data + localfield_offset[ThisTask];
	      import_globalindex = localfield_globalindex + localfield_offset[ThisTask];
	    }

	  for(i = 0; i < localfield_recv[recvTask]; i++)
	    {
	      /* determine offset in local FFT slab */
	      offset =
		import_globalindex[i] - first_slab_of_task[ThisTask] * GRID * ((large_array_offset) GRID2);
	      import_data[i] = rhogrid[offset];
	    }

	  if(level > 0)
	    {
	      MPI_Sendrecv(import_data,
			   localfield_recv[recvTask] * sizeof(fftw_real), MPI_BYTE,
			   recvTask, TAG_NONPERIOD_A,
			   localfield_data + localfield_offset[recvTask],
			   localfield_count[recvTask] * sizeof(fftw_real), MPI_BYTE,
			   recvTask, TAG_NONPERIOD_A, MPI_COMM_WORLD, &status);

	      myfree(import_globalindex);
	      myfree(import_data);
	    }
	}
    }


  /* read out the potential values which all have been assembled in localfield_data */

  for(i = 0, j = 0; i < NumPart; i++)
    {
#ifdef PM_PLACEHIGHRESREGION
      if(grnr == 1)
	if(!(pmforce_is_particle_high_res(P[i].Type, P[i].Pos)))
	  continue;
#endif
      while(j < num_on_grid && (part[j].partindex >> 3) != i)
	j++;

      slab_x = (int) (to_slab_fac * (P[i].Pos[0] - All.Corner[grnr][0]));
      dx = to_slab_fac * (P[i].Pos[0] - All.Corner[grnr][0]) - slab_x;

      slab_y = (int) (to_slab_fac * (P[i].Pos[1] - All.Corner[grnr][1]));
      dy = to_slab_fac * (P[i].Pos[1] - All.Corner[grnr][1]) - slab_y;

      slab_z = (int) (to_slab_fac * (P[i].Pos[2] - All.Corner[grnr][2]));
      dz = to_slab_fac * (P[i].Pos[2] - All.Corner[grnr][2]) - slab_z;

      pot =
	+localfield_data[part[j + 0].localindex] * (1.0 - dx) * (1.0 - dy) * (1.0 - dz)
	+ localfield_data[part[j + 1].localindex] * (1.0 - dx) * (1.0 - dy) * dz
	+ localfield_data[part[j + 2].localindex] * (1.0 - dx) * dy * (1.0 - dz)
	+ localfield_data[part[j + 3].localindex] * (1.0 - dx) * dy * dz
	+ localfield_data[part[j + 4].localindex] * (dx) * (1.0 - dy) * (1.0 - dz)
	+ localfield_data[part[j + 5].localindex] * (dx) * (1.0 - dy) * dz
	+ localfield_data[part[j + 6].localindex] * (dx) * dy * (1.0 - dz)
	+ localfield_data[part[j + 7].localindex] * (dx) * dy * dz;
#if defined(EVALPOTENTIAL) || defined(COMPUTE_POTENTIAL_ENERGY) || defined(OUTPUT_POTENTIAL)
      P[i].Potential += fac * pot;
#endif
    }

  /* free locallist */
  myfree(localfield_recv);
  myfree(localfield_offset);
  myfree(localfield_count);
  myfree(localfield_first);
  myfree(localfield_d_data);
  myfree(localfield_globalindex);

  pm_init_nonperiodic_free();

  if(ThisTask == 0)
    printf(" ..done PM potential.\n");

  return 0;
}


int pm_nonperiodic_compare_sortindex(const void *a, const void *b)
{
  if(part[*(int *) a].globalindex < part[*(int *) b].globalindex) {return -1;}
  if(part[*(int *) a].globalindex > part[*(int *) b].globalindex) {return +1;}
  return 0;
}

/* Stable merge sort of the cell-list index by mesh offset. `depth` > 0 sorts the two halves as concurrent OpenMP tasks, each
 * with its own half of the scratch array; the merges are the same, so the order is identical to the serial sort. */
static void msort_pmnonperiodic_with_tmp(int *b, size_t n, int *t, int depth)
{
  int *tmp;
  int *b1, *b2;
  size_t n1, n2;

  if(n <= 1)
    return;

  n1 = n / 2;
  n2 = n - n1;
  b1 = b;
  b2 = b + n1;

  if(depth > 0 && n > 65536)
    {
#ifdef _OPENMP
#pragma omp task
#endif
      msort_pmnonperiodic_with_tmp(b1, n1, t, depth - 1);
      msort_pmnonperiodic_with_tmp(b2, n2, t + n1, depth - 1);
#ifdef _OPENMP
#pragma omp taskwait
#endif
    }
  else
    {
      msort_pmnonperiodic_with_tmp(b1, n1, t, 0);
      msort_pmnonperiodic_with_tmp(b2, n2, t, 0);
    }

  tmp = t;

  while(n1 > 0 && n2 > 0)
    {
      if(part[*b1].globalindex <= part[*b2].globalindex)
	{
	  --n1;
	  *tmp++ = *b1++;
	}
      else
	{
	  --n2;
	  *tmp++ = *b2++;
	}
    }

  if(n1 > 0)
    memcpy(tmp, b1, n1 * sizeof(int));

  memcpy(b, t, (n - n2) * sizeof(int));
}

void mysort_pmnonperiodic(void *b, size_t n, size_t s, int (*cmp) (const void *, const void *))
{
  const size_t size = n * s;

  int *tmp = (int *) mymalloc("int *tmp", size);

  int depth = 0;
#ifdef _OPENMP
  if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n))
    {for(int nt = omp_get_max_threads(); nt > 1; nt >>= 1) {depth++;} depth += 2;}   /* a few more tasks than threads, for balance */
#endif
  if(depth > 0)
    {
#ifdef _OPENMP
#pragma omp parallel
#pragma omp single
#endif
      msort_pmnonperiodic_with_tmp((int *) b, n, tmp, depth);
    }
  else {msort_pmnonperiodic_with_tmp((int *) b, n, tmp, 0);}

  myfree(tmp);
}


#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
/*! Calculates the long-range tidal field using the PM method.  The potential is
 *  Gaussian filtered with Asmth, given in mesh-cell units. We carry out a CIC
 *  charge assignment, and compute the potenial by Fourier transform
 *  methods. The CIC kernel is deconvolved.
 *  Like the forces the derivatives are calculated by finite differences
 *  of the potential on the grid.
 */

int pmtidaltensor_nonperiodic_diff(int grnr)
{
  double fac, to_slab_fac;
  int i, j, level, recvTask;
  long flag, flagsum;
  int xx, yy, zz;
  int slab_x, slab_y, slab_z;
  int slab_xx, slab_yy, slab_zz;
  int num_on_grid, num_field_points;
  int *localfield_count, *localfield_first, *localfield_offset, *localfield_recv;
  large_array_offset offset, *localfield_globalindex, *import_globalindex;
  d_fftw_real *localfield_d_data, *import_d_data;
  fftw_real *localfield_data;
  MPI_Status status;



#ifdef DM_SCALARFIELD_SCREENING
  int phase;
  double kscreening2;

  kscreening2 = pow(All.BoxSize / All.ScalarScreeningLength / (2 * M_PI), 2);
#endif

  if(ThisTask == 0)
    printf("Starting non-periodic PM-TIDAL calculation (grid=%d , presently allocated=%g MB).\n", grnr,
	   AllocatedBytes / (1024.0 * 1024.0));

  fac = All.G / pow(All.TotalMeshSize[grnr], 4) * pow(All.TotalMeshSize[grnr] / GRID, 3);	/* to get potential */
  fac *= 1 / (2 * All.TotalMeshSize[grnr] / GRID);	/* for finite differencing */

  to_slab_fac = GRID / All.TotalMeshSize[grnr];


  /* first, check whether all particles lie in the allowed region */

  for(i = 0, flag = 0; i < NumPart; i++)
    {
#ifdef PM_PLACEHIGHRESREGION
      if(grnr == 0 || (grnr == 1 && pmforce_is_particle_high_res(P[i].Type, P[i].Pos)))
#endif
	{
	  for(j = 0; j < 3; j++)
	    {
	      if(P[i].Pos[j] < All.Xmintot[grnr][j] || P[i].Pos[j] > All.Xmaxtot[grnr][j])
		{
		  if(flag == 0)
		    {
		      printf
			("Particle Id=%llu on task=%d with coordinates (%g|%g|%g) lies outside PM mesh.\nStopping\n",
			 (unsigned long long) P[i].ID, ThisTask, P[i].Pos[0], P[i].Pos[1], P[i].Pos[2]);
		      fflush(stdout);
		    }
		  flag++;
		  break;
		}
	    }
	}
    }

  MPI_Allreduce(&flag, &flagsum, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  if(flagsum > 0)
    {
      if(ThisTask == 0)
	{
	  printf("In total %ld particles were outside allowed range.\n", flagsum);
	  fflush(stdout);
	}
      return 1;			/* error - need to return because particles were outside allowed range */
    }

  pm_init_nonperiodic_allocate();

  int reuse_potential = 0;
#ifndef DM_SCALARFIELD_SCREENING
  if(pm_nonperiodic_potential_valid_grnr == grnr)
    {
      reuse_potential = 1;
      pm_nonperiodic_potential_valid_grnr = -1;
    }
#endif

#ifdef DM_SCALARFIELD_SCREENING
  for(phase = 0; phase < 2; phase++)
    {
#endif


      /* determine the cells each particles accesses, and how many particles lie on the grid patch */
      for(i = 0, num_on_grid = 0; i < NumPart; i++)
	{
#ifdef DM_SCALARFIELD_SCREENING
	  if(phase == 1)
	    if(P[i].Type == 0)	/* don't bin baryonic mass in this phase */
	      continue;
#endif
	  if(P[i].Pos[0] < All.Corner[grnr][0] || P[i].Pos[0] >= All.UpperCorner[grnr][0])
	    continue;
	  if(P[i].Pos[1] < All.Corner[grnr][1] || P[i].Pos[1] >= All.UpperCorner[grnr][1])
	    continue;
	  if(P[i].Pos[2] < All.Corner[grnr][2] || P[i].Pos[2] >= All.UpperCorner[grnr][2])
	    continue;

	  slab_x = (int) (to_slab_fac * (P[i].Pos[0] - All.Corner[grnr][0]));
	  slab_y = (int) (to_slab_fac * (P[i].Pos[1] - All.Corner[grnr][1]));
	  slab_z = (int) (to_slab_fac * (P[i].Pos[2] - All.Corner[grnr][2]));

	  for(xx = 0; xx < 2; xx++)
	    for(yy = 0; yy < 2; yy++)
	      for(zz = 0; zz < 2; zz++)
		{
		  slab_xx = slab_x + xx;
		  slab_yy = slab_y + yy;
		  slab_zz = slab_z + zz;

		  offset = ((large_array_offset) GRID2) * (GRID * slab_xx + slab_yy) + slab_zz;

		  part[num_on_grid].partindex = (i << 3) + (xx << 2) + (yy << 1) + zz;
		  part[num_on_grid].globalindex = offset;
		  part_sortindex[num_on_grid] = num_on_grid;
		  num_on_grid++;
		}
	}

      /* note: num_on_grid can be up to 8 times larger than the particle number,  
         but num_field_points will generally be much smaller */

      /* bring the part-field into the order of the accessed cells. This allow the removal of duplicates */
      mysort_pmnonperiodic(part_sortindex, num_on_grid, sizeof(int), pm_nonperiodic_compare_sortindex);

      /* determine the number of unique field points */
      num_field_points = pm_nonperiodic_count_field_points(num_on_grid);

      /* allocate the local field */
      localfield_globalindex =
	(large_array_offset *) mymalloc("localfield_globalindex",
					num_field_points * sizeof(large_array_offset));
      localfield_d_data =
	(d_fftw_real *) mymalloc("localfield_d_data", num_field_points * sizeof(d_fftw_real));
      localfield_data = (fftw_real *) localfield_d_data;
      localfield_first = (int *) mymalloc("localfield_first", NTask * sizeof(int));
      localfield_count = (int *) mymalloc("localfield_count", NTask * sizeof(int));
      localfield_offset = (int *) mymalloc("localfield_offset", NTask * sizeof(int));
      localfield_recv = (int *) mymalloc("localfield_recv", NTask * sizeof(int));   /* what each rank sends this one */



      /* establish the cross link between the part[] array and the local list of 
         mesh points. Also, count on which CPU how many of the needed field points are stored */
      num_field_points = pm_nonperiodic_link_field_points(num_on_grid, localfield_globalindex, localfield_first, localfield_count);


      for(i = 1, localfield_offset[0] = 0; i < NTask; i++)
	localfield_offset[i] = localfield_offset[i - 1] + localfield_count[i - 1];


      MPI_Alltoall(localfield_count, 1, MPI_INT, localfield_recv, 1, MPI_INT, MPI_COMM_WORLD);

      if(reuse_potential)
	{
	  report_memory_usage(&HighMark_pmnonperiodic, "PM_NONPERIODIC");
	}
      else
	{
	  /* now bin the local particle data onto the mesh list */
	  pm_nonperiodic_cic_bin(grnr, to_slab_fac, localfield_d_data, num_field_points, num_on_grid);

	  /* clear local FFT-mesh density field */
	  pm_nonperiodic_zero(d_rhogrid, fftsize);

	  /* exchange data and add contributions to the local mesh-path */

	  for(level = 0; level < (1 << PTask); level++)	/* note: for level=0, target is the same task */
	    {
	      recvTask = ThisTask ^ level;

	      if(recvTask < NTask)
		{
		  if(level > 0)
		    {
		      import_d_data =
			(d_fftw_real *) mymalloc("import_d_data", localfield_recv[recvTask] *
						 sizeof(d_fftw_real));
		      import_globalindex =
			(large_array_offset *) mymalloc("import_globalindex",
							localfield_recv[recvTask] * sizeof(large_array_offset));

		      if(localfield_count[recvTask] > 0
			 || localfield_recv[recvTask] > 0)
			{
			  MPI_Sendrecv(localfield_d_data + localfield_offset[recvTask],
				       localfield_count[recvTask] * sizeof(d_fftw_real),
				       MPI_BYTE, recvTask, TAG_NONPERIOD_A, import_d_data,
				       localfield_recv[recvTask] * sizeof(d_fftw_real),
				       MPI_BYTE, recvTask, TAG_NONPERIOD_A, MPI_COMM_WORLD, &status);

			  MPI_Sendrecv(localfield_globalindex + localfield_offset[recvTask],
				       localfield_count[recvTask] * sizeof(large_array_offset),
				       MPI_BYTE, recvTask, TAG_NONPERIOD_B, import_globalindex,
				       localfield_recv[recvTask] * sizeof(large_array_offset),
				       MPI_BYTE, recvTask, TAG_NONPERIOD_B, MPI_COMM_WORLD, &status);
			}
		    }
		  else
		    {
		      import_d_data = localfield_d_data + localfield_offset[ThisTask];
		      import_globalindex = localfield_globalindex + localfield_offset[ThisTask];
		    }

		  pm_nonperiodic_scatter_into_slab(d_rhogrid, import_d_data, import_globalindex, localfield_recv[recvTask]);

		  if(level > 0)
		    {
		      myfree(import_globalindex);
		      myfree(import_d_data);
		    }
		}
	    }

	  report_memory_usage(&HighMark_pmnonperiodic, "PM_NONPERIODIC");

	  /* Do the FFT of the density field */
	  fftw_execute(fft_forward_plan);

	  /* multiply with the Fourier transform of the Green's function (kernel) */
	  {
	    const long long kspace_work = (long long) nslab_y * (long long) GRID * (long long) (GRID / 2 + 1);
	    const int kspace_threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, kspace_work);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(kspace_threaded)
#endif
	    for(long y_i = 0; y_i < (long) nslab_y; y_i++)
	      for(long x_i = 0; x_i < GRID; x_i++)
		{
		  const size_t row_base = (size_t) GRID * (GRID / 2 + 1) * y_i + (size_t) (GRID / 2 + 1) * x_i;
		  for(long z_i = 0; z_i < GRID / 2 + 1; z_i++)
		    {
		      const size_t ip_i = row_base + z_i;
		      double re_i, im_i;
#ifdef DM_SCALARFIELD_SCREENING
		      if(phase == 1)
			{
			  re_i = cmplx_re(fft_of_rhogrid[ip_i]) * cmplx_re(fft_of_kernel_scalarfield[grnr][ip_i]) -
			         cmplx_im(fft_of_rhogrid[ip_i]) * cmplx_im(fft_of_kernel_scalarfield[grnr][ip_i]);
			  im_i = cmplx_re(fft_of_rhogrid[ip_i]) * cmplx_im(fft_of_kernel_scalarfield[grnr][ip_i]) +
			         cmplx_im(fft_of_rhogrid[ip_i]) * cmplx_re(fft_of_kernel_scalarfield[grnr][ip_i]);
			}
		      else
#endif
			{
			  re_i = cmplx_re(fft_of_rhogrid[ip_i]) * cmplx_re(fft_of_kernel[grnr][ip_i]) -
			         cmplx_im(fft_of_rhogrid[ip_i]) * cmplx_im(fft_of_kernel[grnr][ip_i]);
			  im_i = cmplx_re(fft_of_rhogrid[ip_i]) * cmplx_im(fft_of_kernel[grnr][ip_i]) +
			         cmplx_im(fft_of_rhogrid[ip_i]) * cmplx_re(fft_of_kernel[grnr][ip_i]);
			}
		      cmplx_re(fft_of_rhogrid[ip_i]) = re_i;
		      cmplx_im(fft_of_rhogrid[ip_i]) = im_i;
		    }
		}
	  }

	  /* get the potential by inverse FFT */
	  fftw_execute(fft_inverse_plan);
	}

      /* Now rhogrid holds the potential: compute all 6 tidal components via shared OpenMP helper */
      int tidal_phase = 0;
#ifdef DM_SCALARFIELD_SCREENING
      tidal_phase = phase;
#endif
      pm_nonperiodic_eval_tidal_diff_from_potential(grnr, tidal_phase, fac, to_slab_fac, num_on_grid,
                                                    localfield_globalindex, localfield_count,
                                                    localfield_offset, localfield_recv, localfield_data);

      /* free locallist */
      myfree(localfield_recv);
      myfree(localfield_offset);
      myfree(localfield_count);
      myfree(localfield_first);
      myfree(localfield_d_data);
      myfree(localfield_globalindex);
#ifdef DM_SCALARFIELD_SCREENING
    }
#endif

  pm_init_nonperiodic_free();

  if(ThisTask == 0)
    printf(" ..done PM-TIDAL.\n");

  return 0;
}


/*! Calculates the long-range tidal field using the PM method.  The potential is
 *  Gaussian filtered with Asmth, given in mesh-cell units. We carry out a CIC
 *  charge assignment, and compute the potenial by Fourier transform
 *  methods. The CIC kernel is deconvolved.
 *  Note that the k's need a pre-factor of 2 M_PI / All.BoxSize.
 *  The procedure calculates the second derivates of the gravitational potential by "pulling" down k's in fourier space.
 *  Component specifies the entry in the tidal field tensor that should be calculated:
 *  0=xx 1=xy 2=xz 3=yy 4=yz 5=zz
 */
int pmtidaltensor_nonperiodic_fourier(int grnr, int component)
{
  double dx, dy, dz;
  double kx, ky, kz;
  double fac, to_slab_fac;
  double re, im, tidal;
  int i, j, level, sendTask, recvTask;
  long flag, flagsum;
  int x, y, z, ip;
  int xx, yy, zz, pindex;
  int slab_x, slab_y, slab_z;
  int slab_xx, slab_yy, slab_zz;
  int num_on_grid, num_field_points;
  int *localfield_count, *localfield_first, *localfield_offset, *localfield_recv;
  large_array_offset offset, *localfield_globalindex, *import_globalindex;
  d_fftw_real *localfield_d_data, *import_d_data;
  fftw_real *localfield_data, *import_data;
  MPI_Status status;

  PRINT_STATUS("Starting non-periodic PM-Tidaltensor (component=%d) calculation (grid=%d , presently allocated=%g MB).", component, grnr, AllocatedBytes / (1024.0 * 1024.0));
  fac = All.G / pow(All.TotalMeshSize[grnr], 4) * pow(All.TotalMeshSize[grnr] / GRID, 3);	/* to get potential */
  to_slab_fac = GRID / All.TotalMeshSize[grnr];


  /* first, check whether all particles lie in the allowed region */

  for(i = 0, flag = 0; i < NumPart; i++)
    {
#ifdef PM_PLACEHIGHRESREGION
      if(grnr == 0 || (grnr == 1 && pmforce_is_particle_high_res(P[i].Type, P[i].Pos)))
#endif
	{
	  for(j = 0; j < 3; j++)
	    {
	      if(P[i].Pos[j] < All.Xmintot[grnr][j] || P[i].Pos[j] > All.Xmaxtot[grnr][j])
		{
		  if(flag == 0)
		    {
		      printf
			("Particle Id=%llu on task=%d with coordinates (%g|%g|%g) lies outside PM mesh.\nStopping\n",
			 (unsigned long long) P[i].ID, ThisTask, P[i].Pos[0], P[i].Pos[1], P[i].Pos[2]);
		      fflush(stdout);
		    }
		  flag++;
		  break;
		}
	    }
	}
    }

  MPI_Allreduce(&flag, &flagsum, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  if(flagsum > 0)
    {
      if(ThisTask == 0)
	{
	  printf("In total %ld particles were outside allowed range.\n", flagsum);
	  fflush(stdout);
	}
      return 1;			/* error - need to return because particles were outside allowed range */
    }

  if(component < -1 || component > 5) { endrun(68689); return 0; }
  int comp_begin = component, comp_end = component;
  if(component < 0)
    {
      comp_begin = 0;
      comp_end = 5;
    }

  pm_init_nonperiodic_allocate();
  pm_nonperiodic_potential_valid_grnr = -1;

  /* determine the cells each particles accesses, and how many particles lie on the grid patch */
  for(i = 0, num_on_grid = 0; i < NumPart; i++)
    {
      if(P[i].Pos[0] < All.Corner[grnr][0] || P[i].Pos[0] >= All.UpperCorner[grnr][0])
	continue;
      if(P[i].Pos[1] < All.Corner[grnr][1] || P[i].Pos[1] >= All.UpperCorner[grnr][1])
	continue;
      if(P[i].Pos[2] < All.Corner[grnr][2] || P[i].Pos[2] >= All.UpperCorner[grnr][2])
	continue;

      slab_x = (int) (to_slab_fac * (P[i].Pos[0] - All.Corner[grnr][0]));
      slab_y = (int) (to_slab_fac * (P[i].Pos[1] - All.Corner[grnr][1]));
      slab_z = (int) (to_slab_fac * (P[i].Pos[2] - All.Corner[grnr][2]));

      for(xx = 0; xx < 2; xx++)
	for(yy = 0; yy < 2; yy++)
	  for(zz = 0; zz < 2; zz++)
	    {
	      slab_xx = slab_x + xx;
	      slab_yy = slab_y + yy;
	      slab_zz = slab_z + zz;

	      offset = GRID2 * (GRID * slab_xx + slab_yy) + slab_zz;

	      part[num_on_grid].partindex = (i << 3) + (xx << 2) + (yy << 1) + zz;
	      part[num_on_grid].globalindex = offset;
	      part_sortindex[num_on_grid] = num_on_grid;
	      num_on_grid++;
	    }
    }

  /* note: num_on_grid can be up to 8 times larger than the particle number,  
     but num_field_points will generally be much smaller */

  /* bring the part-field into the order of the accessed cells. This allow the removal of duplicates */
  mysort_pmnonperiodic(part_sortindex, num_on_grid, sizeof(int), pm_nonperiodic_compare_sortindex);

  /* determine the number of unique field points */
  num_field_points = pm_nonperiodic_count_field_points(num_on_grid);

  /* allocate the local field */
  localfield_globalindex =
    (large_array_offset *) mymalloc("localfield_globalindex", num_field_points * sizeof(large_array_offset));
  localfield_d_data = (d_fftw_real *) mymalloc("localfield_d_data", num_field_points * sizeof(d_fftw_real));
  localfield_data = (fftw_real *) localfield_d_data;
  localfield_first = (int *) mymalloc("localfield_first", NTask * sizeof(int));
  localfield_count = (int *) mymalloc("localfield_count", NTask * sizeof(int));
  localfield_offset = (int *) mymalloc("localfield_offset", NTask * sizeof(int));
  localfield_recv = (int *) mymalloc("localfield_recv", NTask * sizeof(int));   /* what each rank sends this one */



  /* establish the cross link between the part[] array and the local list of 
     mesh points. Also, count on which CPU how many of the needed field points are stored */
  num_field_points = pm_nonperiodic_link_field_points(num_on_grid, localfield_globalindex, localfield_first, localfield_count);


  for(i = 1, localfield_offset[0] = 0; i < NTask; i++)
    localfield_offset[i] = localfield_offset[i - 1] + localfield_count[i - 1];


  /* now bin the local particle data onto the mesh list */

  for(i = 0; i < num_field_points; i++)
    localfield_d_data[i] = 0;

  for(i = 0; i < num_on_grid; i += 8)
    {
      pindex = (part[i].partindex >> 3);
        if(P[pindex].GravitatingMass()<=0) continue;

      slab_x = (int) (to_slab_fac * (P[pindex].Pos[0] - All.Corner[grnr][0]));
      slab_y = (int) (to_slab_fac * (P[pindex].Pos[1] - All.Corner[grnr][1]));
      slab_z = (int) (to_slab_fac * (P[pindex].Pos[2] - All.Corner[grnr][2]));

      dx = to_slab_fac * (P[pindex].Pos[0] - All.Corner[grnr][0]) - slab_x;
      dy = to_slab_fac * (P[pindex].Pos[1] - All.Corner[grnr][1]) - slab_y;
      dz = to_slab_fac * (P[pindex].Pos[2] - All.Corner[grnr][2]) - slab_z;

      localfield_d_data[part[i + 0].localindex] += P[pindex].GravitatingMass() * (1.0 - dx) * (1.0 - dy) * (1.0 - dz);
      localfield_d_data[part[i + 1].localindex] += P[pindex].GravitatingMass() * (1.0 - dx) * (1.0 - dy) * dz;
      localfield_d_data[part[i + 2].localindex] += P[pindex].GravitatingMass() * (1.0 - dx) * dy * (1.0 - dz);
      localfield_d_data[part[i + 3].localindex] += P[pindex].GravitatingMass() * (1.0 - dx) * dy * dz;
      localfield_d_data[part[i + 4].localindex] += P[pindex].GravitatingMass() * (dx) * (1.0 - dy) * (1.0 - dz);
      localfield_d_data[part[i + 5].localindex] += P[pindex].GravitatingMass() * (dx) * (1.0 - dy) * dz;
      localfield_d_data[part[i + 6].localindex] += P[pindex].GravitatingMass() * (dx) * dy * (1.0 - dz);
      localfield_d_data[part[i + 7].localindex] += P[pindex].GravitatingMass() * (dx) * dy * dz;
    }


  /* clear local FFT-mesh density field */
  for(i = 0; i < fftsize; i++)
    d_rhogrid[i] = 0;

  /* exchange data and add contributions to the local mesh-path */

  MPI_Alltoall(localfield_count, 1, MPI_INT, localfield_recv, 1, MPI_INT, MPI_COMM_WORLD);

  for(level = 0; level < (1 << PTask); level++)	/* note: for level=0, target is the same task */
    {
      sendTask = ThisTask;
      recvTask = ThisTask ^ level;

      if(recvTask < NTask)
	{
	  if(level > 0)
	    {
	      import_d_data =
		(d_fftw_real *) mymalloc("import_d_data",
					 localfield_recv[recvTask] * sizeof(d_fftw_real));
	      import_globalindex =
		(large_array_offset *) mymalloc("import_globalindex",
						localfield_recv[recvTask] * sizeof(large_array_offset));

	      if(localfield_count[recvTask] > 0
		 || localfield_recv[recvTask] > 0)
		{
		  MPI_Sendrecv(localfield_d_data + localfield_offset[recvTask],
			       localfield_count[recvTask] * sizeof(d_fftw_real), MPI_BYTE,
			       recvTask, TAG_NONPERIOD_A,
			       import_d_data,
			       localfield_recv[recvTask] * sizeof(d_fftw_real), MPI_BYTE,
			       recvTask, TAG_NONPERIOD_A, MPI_COMM_WORLD, &status);

		  MPI_Sendrecv(localfield_globalindex + localfield_offset[recvTask],
			       localfield_count[recvTask] * sizeof(large_array_offset),
			       MPI_BYTE, recvTask, TAG_NONPERIOD_B, import_globalindex,
			       localfield_recv[recvTask] * sizeof(large_array_offset),
			       MPI_BYTE, recvTask, TAG_NONPERIOD_B, MPI_COMM_WORLD, &status);
		}
	    }
	  else
	    {
	      import_d_data = localfield_d_data + localfield_offset[ThisTask];
	      import_globalindex = localfield_globalindex + localfield_offset[ThisTask];
	    }

	  for(i = 0; i < localfield_recv[recvTask]; i++)
	    {
	      /* determine offset in local FFT slab */
	      offset =
		import_globalindex[i] - first_slab_of_task[ThisTask] * GRID * ((large_array_offset) GRID2);

	      d_rhogrid[offset] += import_d_data[i];
	    }

	  if(level > 0)
	    {
	      myfree(import_globalindex);
	      myfree(import_d_data);
	    }
	}
    }

  /* Do the FFT of the density field ONCE and preserve spectrum in tidal_workspace across components */
  fftw_execute(fft_forward_plan);
  if(comp_begin < comp_end)
    memcpy(tidal_workspace, fft_of_rhogrid, maxfftsize * sizeof(d_fftw_real));

  for(int cur_comp = comp_begin; cur_comp <= comp_end; cur_comp++)
    {
      if(cur_comp > comp_begin)
	memcpy(fft_of_rhogrid, tidal_workspace, maxfftsize * sizeof(d_fftw_real));

      /* multiply with the Fourier transform of the Green's function (kernel) */

      for(y = 0; y < nslab_y; y++)
	for(x = 0; x < GRID; x++)
	  for(z = 0; z < GRID / 2 + 1; z++)
	    {
	      ip = GRID * (GRID / 2 + 1) * y + (GRID / 2 + 1) * x + z;

	      re =
		cmplx_re(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel[grnr][ip]) -
		cmplx_im(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel[grnr][ip]);

	      im =
		cmplx_re(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel[grnr][ip]) +
		cmplx_im(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel[grnr][ip]);

	      cmplx_re(fft_of_rhogrid[ip]) = re;
	      cmplx_im(fft_of_rhogrid[ip]) = im;

	      if(x > PMGRID / 2)
		kx = x - PMGRID;
	      else
		kx = x;
	      if(y > PMGRID / 2)
		ky = y - PMGRID;
	      else
		ky = y;
	      if(z > PMGRID / 2)
		kz = z - PMGRID;
	      else
		kz = z;


	      /* modify greens function to get second derivatives of potential ("pulling" down k's) */
	      if(cur_comp == 0)
		{
		  cmplx_re(fft_of_rhogrid[ip]) *= kx * kx;
		  cmplx_im(fft_of_rhogrid[ip]) *= kx * kx;
		}
	      if(cur_comp == 1)
		{
		  cmplx_re(fft_of_rhogrid[ip]) *= kx * ky;
		  cmplx_im(fft_of_rhogrid[ip]) *= kx * ky;
		}
	      if(cur_comp == 2)
		{
		  cmplx_re(fft_of_rhogrid[ip]) *= kx * kz;
		  cmplx_im(fft_of_rhogrid[ip]) *= kx * kz;
		}
	      if(cur_comp == 3)
		{
		  cmplx_re(fft_of_rhogrid[ip]) *= ky * ky;
		  cmplx_im(fft_of_rhogrid[ip]) *= ky * ky;
		}
	      if(cur_comp == 4)
		{
		  cmplx_re(fft_of_rhogrid[ip]) *= ky * kz;
		  cmplx_im(fft_of_rhogrid[ip]) *= ky * kz;
		}
	      if(cur_comp == 5)
		{
		  cmplx_re(fft_of_rhogrid[ip]) *= kz * kz;
		  cmplx_im(fft_of_rhogrid[ip]) *= kz * kz;
		}

	      /* pre factor = (2*M_PI) / All.BoxSize */
	      /* note: tidal tensor = - d^2 Phi/ dx_i dx_j  -- make sure the sign is correct here -- */
	      cmplx_re(fft_of_rhogrid[ip]) *= (2 * M_PI) * (2 * M_PI) / (All.TotalMeshSize[grnr] * All.TotalMeshSize[grnr]);
	      cmplx_im(fft_of_rhogrid[ip]) *= (2 * M_PI) * (2 * M_PI) / (All.TotalMeshSize[grnr] * All.TotalMeshSize[grnr]);

	    }

      /* get the tidalfield by inverse FFT */
      fftw_execute(fft_inverse_plan);

      /* Now rhogrid holds the tidalfield */

      /* send the tidalfield components to the right processors */

      for(level = 0; level < (1 << PTask); level++)	/* note: for level=0, target is the same task */
	{
	  sendTask = ThisTask;
	  recvTask = ThisTask ^ level;

	  if(recvTask < NTask)
	    {
	      if(level > 0)
		{
		  import_data =
		    (fftw_real *) mymalloc("import_data",
					   localfield_recv[recvTask] * sizeof(fftw_real));
		  import_globalindex =
		    (large_array_offset *) mymalloc("import_globalindex",
						    localfield_recv[recvTask] * sizeof(large_array_offset));

		  if(localfield_count[recvTask] > 0
		     || localfield_recv[recvTask] > 0)
		    {
		      MPI_Sendrecv(localfield_globalindex + localfield_offset[recvTask],
				   localfield_count[recvTask] * sizeof(large_array_offset),
				   MPI_BYTE, recvTask, TAG_NONPERIOD_C, import_globalindex,
				   localfield_recv[recvTask] * sizeof(large_array_offset),
				   MPI_BYTE, recvTask, TAG_NONPERIOD_C, MPI_COMM_WORLD, &status);
		    }
		}
	      else
		{
		  import_data = localfield_data + localfield_offset[ThisTask];
		  import_globalindex = localfield_globalindex + localfield_offset[ThisTask];
		}

	      for(i = 0; i < localfield_recv[recvTask]; i++)
		{
		  /* determine offset in local FFT slab */
		  offset =
		    import_globalindex[i] - first_slab_of_task[ThisTask] * GRID * ((large_array_offset) GRID2);
		  import_data[i] = rhogrid[offset];
		}

	      if(level > 0)
		{
		  MPI_Sendrecv(import_data,
			       localfield_recv[recvTask] * sizeof(fftw_real), MPI_BYTE,
			       recvTask, TAG_NONPERIOD_A,
			       localfield_data + localfield_offset[recvTask],
			       localfield_count[recvTask] * sizeof(fftw_real), MPI_BYTE,
			       recvTask, TAG_NONPERIOD_A, MPI_COMM_WORLD, &status);

		  myfree(import_globalindex);
		  myfree(import_data);
		}
	    }
	}

      /* read out the potential values which all have been assembled in localfield_data */

      for(i = 0, j = 0; i < NumPart; i++)
	{
#ifdef PM_PLACEHIGHRESREGION
	  if(grnr == 1)
	    if(!(pmforce_is_particle_high_res(P[i].Type, P[i].Pos)))
	      continue;
#endif
	  while(j < num_on_grid && (part[j].partindex >> 3) != i)
	    j++;

	  slab_x = (int) (to_slab_fac * (P[i].Pos[0] - All.Corner[grnr][0]));
	  dx = to_slab_fac * (P[i].Pos[0] - All.Corner[grnr][0]) - slab_x;

	  slab_y = (int) (to_slab_fac * (P[i].Pos[1] - All.Corner[grnr][1]));
	  dy = to_slab_fac * (P[i].Pos[1] - All.Corner[grnr][1]) - slab_y;

	  slab_z = (int) (to_slab_fac * (P[i].Pos[2] - All.Corner[grnr][2]));
	  dz = to_slab_fac * (P[i].Pos[2] - All.Corner[grnr][2]) - slab_z;

	  tidal =
	    +localfield_data[part[j + 0].localindex] * (1.0 - dx) * (1.0 - dy) * (1.0 - dz)
	    + localfield_data[part[j + 1].localindex] * (1.0 - dx) * (1.0 - dy) * dz
	    + localfield_data[part[j + 2].localindex] * (1.0 - dx) * dy * (1.0 - dz)
	    + localfield_data[part[j + 3].localindex] * (1.0 - dx) * dy * dz
	    + localfield_data[part[j + 4].localindex] * (dx) * (1.0 - dy) * (1.0 - dz)
	    + localfield_data[part[j + 5].localindex] * (dx) * (1.0 - dy) * dz
	    + localfield_data[part[j + 6].localindex] * (dx) * dy * (1.0 - dz)
	    + localfield_data[part[j + 7].localindex] * (dx) * dy * dz;

	  tidal *= fac;
	  if(cur_comp == 0)
	    {
	      P[i].tidal_tensorpsPM[0][0] += tidal;
	    }
	  if(cur_comp == 1)
	    {
	      P[i].tidal_tensorpsPM[0][1] += tidal;
	    }
	  if(cur_comp == 2)
	    {
	      P[i].tidal_tensorpsPM[0][2] += tidal;
	    }
	  if(cur_comp == 3)
	    {
	      P[i].tidal_tensorpsPM[1][1] += tidal;
	    }
	  if(cur_comp == 4)
	    {
	      P[i].tidal_tensorpsPM[1][2] += tidal;
	    }
	  if(cur_comp == 5)
	    {
	      P[i].tidal_tensorpsPM[2][2] += tidal;
	    }

	}
    }

  /* free locallist */
  myfree(localfield_recv);
  myfree(localfield_offset);
  myfree(localfield_count);
  myfree(localfield_first);
  myfree(localfield_d_data);
  myfree(localfield_globalindex);

  pm_init_nonperiodic_free();
  PRINT_STATUS(" ..done PM-Tidaltensor (component=%d)", component);
    return 0;
}

#endif /*COMPUTE_TIDAL_TENSOR_IN_GRAVTREE*/
#endif
#endif
