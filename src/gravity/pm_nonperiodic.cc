#include <mpi.h>
#include <cstdint>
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

/*! Build the non-periodic CIC cell list in parallel while preserving particle order 0..NumPart-1. */
static long pm_nonperiodic_build_cell_list(int grnr, int phase, double to_slab_fac)
{
  (void) phase;
  const double c0 = All.Corner[grnr][0], c1 = All.Corner[grnr][1], c2 = All.Corner[grnr][2];
  const double u0 = All.UpperCorner[grnr][0], u1 = All.UpperCorner[grnr][1], u2 = All.UpperCorner[grnr][2];
  int nthreads = 1;
#ifdef _OPENMP
  if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) NumPart)) {nthreads = omp_get_max_threads();}
#endif
  std::vector<long> counts((size_t) nthreads + 1, 0);
  int nthreads_used = 1;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
#endif
  {
    int tid = 0, nt = 1;
#ifdef _OPENMP
    tid = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
    const long lo = ((long) NumPart * tid) / nt;
    const long hi = ((long) NumPart * (tid + 1)) / nt;
    long cnt = 0;
    for(long i = lo; i < hi; i++)
      {
#ifdef DM_SCALARFIELD_SCREENING
        if(phase == 1 && P[i].Type == 0) {continue;}
#endif
        if(P[i].Pos[0] < c0 || P[i].Pos[0] >= u0) {continue;}
        if(P[i].Pos[1] < c1 || P[i].Pos[1] >= u1) {continue;}
        if(P[i].Pos[2] < c2 || P[i].Pos[2] >= u2) {continue;}
        cnt++;
      }
    counts[(size_t) tid + 1] = cnt;
#ifdef _OPENMP
#pragma omp barrier
#pragma omp single
#endif
    {
      nthreads_used = nt;
      for(int t = 1; t <= nt; t++) {counts[(size_t) t] += counts[(size_t) t - 1];}
    }
    long out = 8 * counts[(size_t) tid];
    for(long i = lo; i < hi; i++)
      {
#ifdef DM_SCALARFIELD_SCREENING
        if(phase == 1 && P[i].Type == 0) {continue;}
#endif
        if(P[i].Pos[0] < c0 || P[i].Pos[0] >= u0) {continue;}
        if(P[i].Pos[1] < c1 || P[i].Pos[1] >= u1) {continue;}
        if(P[i].Pos[2] < c2 || P[i].Pos[2] >= u2) {continue;}
        const long slab_x = (long) (to_slab_fac * (P[i].Pos[0] - c0));
        const long slab_y = (long) (to_slab_fac * (P[i].Pos[1] - c1));
        const long slab_z = (long) (to_slab_fac * (P[i].Pos[2] - c2));
        for(long xx = 0; xx < 2; xx++)
          for(long yy = 0; yy < 2; yy++)
            for(long zz = 0; zz < 2; zz++)
              {
                const large_array_offset off = ((large_array_offset) GRID2) * (GRID * (slab_x + xx) + (slab_y + yy)) + (slab_z + zz);
                part[out].partindex = (int) ((i << 3) + (xx << 2) + (yy << 1) + zz);
                part[out].globalindex = off;
                part_sortindex[out] = (int) out;
                out++;
              }
      }
  }
  return 8 * counts[(size_t) nthreads_used];
}

static void pm_nonperiodic_cic_bin(d_fftw_real *field, long num_field_points, long num_on_grid, int grnr, double to_slab_fac)
{
  const double c0 = All.Corner[grnr][0], c1 = All.Corner[grnr][1], c2 = All.Corner[grnr][2];
  const int threaded = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) (num_on_grid / 8));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threaded)
#endif
  for(long k = 0; k < num_field_points; k++) {field[k] = 0;}
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threaded)
#endif
  for(long k = 0; k < num_on_grid; k += 8)
    {
      const int pindex = (part[k].partindex >> 3);
      if(P[pindex].Mass <= 0) {continue;}
      const double px = to_slab_fac * (P[pindex].Pos[0] - c0);
      const double py = to_slab_fac * (P[pindex].Pos[1] - c1);
      const double pz = to_slab_fac * (P[pindex].Pos[2] - c2);
      const double dx = px - (long) px;
      const double dy = py - (long) py;
      const double dz = pz - (long) pz;
      const double m = P[pindex].Mass;
      const double term[8] = {m * (1.0 - dx) * (1.0 - dy) * (1.0 - dz), m * (1.0 - dx) * (1.0 - dy) * dz,
                              m * (1.0 - dx) * dy * (1.0 - dz),         m * (1.0 - dx) * dy * dz,
                              m * (dx) * (1.0 - dy) * (1.0 - dz),       m * (dx) * (1.0 - dy) * dz,
                              m * (dx) * dy * (1.0 - dz),               m * (dx) * dy * dz};
      if(threaded)
        {
          for(int c = 0; c < 8; c++)
            {
#ifdef _OPENMP
#pragma omp atomic
#endif
              field[part[k + c].localindex] += term[c];
            }
        }
      else {for(int c = 0; c < 8; c++) {field[part[k + c].localindex] += term[c];}}
    }
}

static void pm_nonperiodic_zero(d_fftw_real *a, ptrdiff_t n)
{
  const int threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threaded)
#endif
  for(ptrdiff_t k = 0; k < n; k++) {a[k] = 0;}
}

static void pm_nonperiodic_scatter_into_slab(d_fftw_real *grid, const d_fftw_real *data, const large_array_offset *globalindex, int n)
{
  const large_array_offset base = first_slab_of_task[ThisTask] * GRID * ((large_array_offset) GRID2);
  const int threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threaded)
#endif
  for(int k = 0; k < n; k++) {grid[globalindex[k] - base] += data[k];}
}

static void pm_nonperiodic_gather_from_slab(fftw_real *out, const fftw_real *grid, const large_array_offset *globalindex, int n)
{
  const large_array_offset base = first_slab_of_task[ThisTask] * GRID * ((large_array_offset) GRID2);
  const int threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threaded)
#endif
  for(int k = 0; k < n; k++) {out[k] = grid[globalindex[k] - base];}
}

static inline double pm_nonperiodic_cic_readout_at(int i, long j, int grnr, double to_slab_fac, const fftw_real *field)
{
  const double px = to_slab_fac * (P[i].Pos[0] - All.Corner[grnr][0]);
  const double py = to_slab_fac * (P[i].Pos[1] - All.Corner[grnr][1]);
  const double pz = to_slab_fac * (P[i].Pos[2] - All.Corner[grnr][2]);
  const double dx = px - (long) px;
  const double dy = py - (long) py;
  const double dz = pz - (long) pz;
  return +field[part[j + 0].localindex] * (1.0 - dx) * (1.0 - dy) * (1.0 - dz)
         + field[part[j + 1].localindex] * (1.0 - dx) * (1.0 - dy) * dz
         + field[part[j + 2].localindex] * (1.0 - dx) * dy * (1.0 - dz)
         + field[part[j + 3].localindex] * (1.0 - dx) * dy * dz
         + field[part[j + 4].localindex] * (dx) * (1.0 - dy) * (1.0 - dz)
         + field[part[j + 5].localindex] * (dx) * (1.0 - dy) * dz
         + field[part[j + 6].localindex] * (dx) * dy * (1.0 - dz)
         + field[part[j + 7].localindex] * (dx) * dy * dz;
}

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
int pmforce_nonperiodic(int grnr)
{
  return pmforce_nonperiodic_with_tidal(grnr, 0);
}

int pmforce_nonperiodic_with_tidal(int grnr, int with_tidal)
{
  (void) with_tidal;
  double fac, to_slab_fac;
  double re, im;
  long i, j, level, sendTask, recvTask, flag, flagsum;
  long x, y, z, ip, dim;
  long num_on_grid, num_field_points;
  int *localfield_count, *localfield_first, *localfield_offset, *localfield_recv;
  large_array_offset *localfield_globalindex, *import_globalindex;
  d_fftw_real *localfield_d_data, *import_d_data;
  fftw_real *localfield_data, *import_data;
  MPI_Status status;

#ifdef DM_SCALARFIELD_SCREENING
  int phase; double kscreening2;
  kscreening2 = pow(All.BoxSize / All.ScalarScreeningLength / (2 * M_PI), 2);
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
      const int cur_phase =
#ifdef DM_SCALARFIELD_SCREENING
        phase
#else
        0
#endif
        ;

      /* determine the cells each particle accesses, and how many particles lie on the grid patch */
      num_on_grid = pm_nonperiodic_build_cell_list(grnr, cur_phase, to_slab_fac);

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

      /* now bin the local particle data onto the mesh list */
      pm_nonperiodic_cic_bin(localfield_d_data, num_field_points, num_on_grid, grnr, to_slab_fac);

      /* clear local FFT-mesh density field */
      pm_nonperiodic_zero(d_rhogrid, fftsize);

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

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) private(z,ip,re,im)
#endif
      for(y = 0; y < nslab_y; y++)
	for(x = 0; x < GRID; x++)
	  for(z = 0; z < GRID / 2 + 1; z++)
	    {
	      ip = GRID * (GRID / 2 + 1) * y + (GRID / 2 + 1) * x + z;

#ifdef DM_SCALARFIELD_SCREENING
	      if(phase == 1)
		{
		  re =
		    cmplx_re(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel_scalarfield[grnr][ip]) -
		    cmplx_im(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel_scalarfield[grnr][ip]);

		  im =
		    cmplx_re(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel_scalarfield[grnr][ip]) +
		    cmplx_im(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel_scalarfield[grnr][ip]);
		}
	      else
#endif
		{
		  re =
		    cmplx_re(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel[grnr][ip]) -
		    cmplx_im(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel[grnr][ip]);

		  im =
		    cmplx_re(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel[grnr][ip]) +
		    cmplx_im(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel[grnr][ip]);
		}

	      cmplx_re(fft_of_rhogrid[ip]) = re;
	      cmplx_im(fft_of_rhogrid[ip]) = im;
	    }

      /* get the potential by inverse FFT */
      fftw_execute(fft_inverse_plan);

      /* Now rhogrid holds the potential */

#ifdef EVALPOTENTIAL		/* get the potential if desired */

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
        const double pot_fac = fac * (2 * All.TotalMeshSize[grnr] / GRID);
        const int pot_thr = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) (num_on_grid / 8));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(pot_thr)
#endif
        for(long k = 0; k < num_on_grid; k += 8)
          {
            const int pi = (part[k].partindex >> 3);
#ifdef PM_PLACEHIGHRESREGION
            if(grnr == 1 && !(pmforce_is_particle_high_res(P[pi].Type, P[pi].Pos))) {continue;}
#endif
            P[pi].PM_Potential += pm_nonperiodic_cic_readout_at(pi, k, grnr, to_slab_fac, localfield_data) * pot_fac;
          }
      }
#endif

      /* get the force components by finite differencing the potential for each dimension,
         and send back the results to the right CPUs.
         When COMPUTE_TIDAL_TENSOR_IN_GRAVTREE && with_tidal, compute tidal components 5..0
         from the same potential rhogrid right before force dim=0; tidal dim=0 leaves rhogrid
         already transposeA-transposed, which force dim=0 directly reuses. */
      const long xx_lo = (slabstart_x > 2) ? (long) slabstart_x : 2L;
      const long xx_hi = ((slabstart_x + nslab_x) < (GRID / 2 - 2)) ? (long) (slabstart_x + nslab_x) : (long) (GRID / 2 - 2);
      const int read_thr = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) (num_on_grid / 8));

      for(dim = 2; dim >= 0; dim--)
	{
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
	  if(dim == 0 && with_tidal)
	    {
	      if(ThisTask == 0)
		printf("Starting non-periodic PM-TIDAL calculation (grid=%d , presently allocated=%g MB).\n", grnr,
		       AllocatedBytes / (1024.0 * 1024.0));
	      const double tfac_diag = -2.0 * GRID / All.TotalMeshSize[grnr] * fac;
	      const double tfac_off  = -0.5 * fac * GRID / All.TotalMeshSize[grnr];
	      for(int tdim = 5; tdim >= 0; tdim--)
		{
		  if(tdim == 2)
		    pm_nonperiodic_transposeA(rhogrid, tidal_workspace);
		  if(tdim == 1)
		    {
		      pm_nonperiodic_transposeB(rhogrid, tidal_workspace);
		      pm_nonperiodic_transposeAz(rhogrid, tidal_workspace);
		    }
		  if(tdim == 0)
		    {
		      pm_nonperiodic_transposeBz(rhogrid, tidal_workspace);
		      pm_nonperiodic_transposeA(rhogrid, tidal_workspace);
		    }

		  if(xx_lo < xx_hi)
		    {
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
		      for(long txx = xx_lo; txx < xx_hi; txx++)
			for(long ty = 2; ty < GRID / 2 - 2; ty++)
			  for(long tz = 2; tz < GRID / 2 - 2; tz++)
			    {
			      const long tx = txx - slabstart_x;
			      if(tdim == 0)
				{
				  forcegrid[GRID / 2 * (tx + ty * nslab_x) + tz] =
				    tfac_diag * (rhogrid[GRID / 2 * (tx + (ty - 1) * nslab_x) + tz] +
						 rhogrid[GRID / 2 * (tx + (ty + 1) * nslab_x) + tz] -
						 2.0 * rhogrid[GRID / 2 * (tx + ty * nslab_x) + tz]);
				}
			      else if(tdim == 1)
				{
				  forcegrid[nslab_x * (ty + tz * GRID / 2) + tx] =
				    tfac_off * (rhogrid[nslab_x * ((ty - 1) + (tz - 1) * GRID / 2) + tx] +
						rhogrid[nslab_x * ((ty + 1) + (tz + 1) * GRID / 2) + tx] -
						rhogrid[nslab_x * ((ty - 1) + (tz + 1) * GRID / 2) + tx] -
						rhogrid[nslab_x * ((ty + 1) + (tz - 1) * GRID / 2) + tx]);
				}
			      else if(tdim == 2)
				{
				  forcegrid[GRID / 2 * (tx + ty * nslab_x) + tz] =
				    tfac_off * (rhogrid[GRID / 2 * (tx + (ty - 1) * nslab_x) + (tz - 1)] +
						rhogrid[GRID / 2 * (tx + (ty + 1) * nslab_x) + (tz + 1)] -
						rhogrid[GRID / 2 * (tx + (ty - 1) * nslab_x) + (tz + 1)] -
						rhogrid[GRID / 2 * (tx + (ty + 1) * nslab_x) + (tz - 1)]);
				}
			      else if(tdim == 3)
				{
				  forcegrid[GRID2 * (GRID * tx + ty) + tz] =
				    tfac_diag * (rhogrid[GRID2 * (GRID * tx + (ty - 1)) + tz] +
						 rhogrid[GRID2 * (GRID * tx + (ty + 1)) + tz] -
						 2.0 * rhogrid[GRID2 * (GRID * tx + ty) + tz]);
				}
			      else if(tdim == 4)
				{
				  forcegrid[GRID2 * (ty + tx * GRID) + tz] =
				    tfac_off * (rhogrid[GRID2 * ((ty - 1) + tx * GRID) + (tz - 1)] +
						rhogrid[GRID2 * ((ty + 1) + tx * GRID) + (tz + 1)] -
						rhogrid[GRID2 * ((ty - 1) + tx * GRID) + (tz + 1)] -
						rhogrid[GRID2 * ((ty + 1) + tx * GRID) + (tz - 1)]);
				}
			      else /* tdim == 5 */
				{
				  forcegrid[GRID2 * (GRID * tx + ty) + tz] =
				    tfac_diag * (rhogrid[GRID2 * (GRID * tx + ty) + (tz - 1)] +
						 rhogrid[GRID2 * (GRID * tx + ty) + (tz + 1)] -
						 2.0 * rhogrid[GRID2 * (GRID * tx + ty) + tz]);
				}
			    }
		    }

		  if((tdim == 0) || (tdim == 2))
		    pm_nonperiodic_transposeB(forcegrid, tidal_workspace);
		  if(tdim == 1)
		    pm_nonperiodic_transposeBz(forcegrid, tidal_workspace);

		  for(level = 0; level < (1 << PTask); level++)
		    {
		      sendTask = ThisTask;
		      recvTask = ThisTask ^ level;
		      if(recvTask < NTask)
			{
			  if(level > 0)
			    {
			      import_data = (fftw_real *) mymalloc("import_data", localfield_recv[recvTask] * sizeof(fftw_real));
			      import_globalindex = (large_array_offset *) mymalloc("import_globalindex", localfield_recv[recvTask] * sizeof(large_array_offset));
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

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(read_thr)
#endif
		  for(long k = 0; k < num_on_grid; k += 8)
		    {
		      const int pi = (part[k].partindex >> 3);
#ifdef PM_PLACEHIGHRESREGION
		      if(grnr == 1 && !(pmforce_is_particle_high_res(P[pi].Type, P[pi].Pos))) {continue;}
#endif
		      const double tval = pm_nonperiodic_cic_readout_at(pi, k, grnr, to_slab_fac, localfield_data);
		      if(tdim == 0)      {P[pi].tidal_tensorpsPM[0][0] += tval;}
		      else if(tdim == 1) {P[pi].tidal_tensorpsPM[0][1] += tval;}
		      else if(tdim == 2) {P[pi].tidal_tensorpsPM[0][2] += tval;}
		      else if(tdim == 3) {P[pi].tidal_tensorpsPM[1][1] += tval;}
		      else if(tdim == 4) {P[pi].tidal_tensorpsPM[1][2] += tval;}
		      else               {P[pi].tidal_tensorpsPM[2][2] += tval;}
		    }
		}
	      if(ThisTask == 0) {printf(" ..done PM-TIDAL.\n");}
	    }
	  else
#endif
	  if(dim == 0)
	    pm_nonperiodic_transposeA(rhogrid, forcegrid);	/* compute the transpose of the potential field */

	  if(xx_lo < xx_hi)
	    {
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
	      for(long fxx = xx_lo; fxx < xx_hi; fxx++)
		for(long fy = 2; fy < GRID / 2 - 2; fy++)
		  for(long fz = 2; fz < GRID / 2 - 2; fz++)
		    {
		      const long fx = fxx - slabstart_x;
		      if(dim == 0)
			{
			  forcegrid[GRID / 2 * (fx + fy * nslab_x) + fz] =
			    fac * ((4.0 / 3) * (rhogrid[GRID / 2 * (fx + (fy - 1) * nslab_x) + fz] -
						rhogrid[GRID / 2 * (fx + (fy + 1) * nslab_x) + fz]) -
				   (1.0 / 6) * (rhogrid[GRID / 2 * (fx + (fy - 2) * nslab_x) + fz] -
						rhogrid[GRID / 2 * (fx + (fy + 2) * nslab_x) + fz]));
			}
		      else if(dim == 1)
			{
			  forcegrid[GRID2 * (GRID * fx + fy) + fz] =
			    fac * ((4.0 / 3) * (rhogrid[GRID2 * (GRID * fx + (fy - 1)) + fz] -
						rhogrid[GRID2 * (GRID * fx + (fy + 1)) + fz]) -
				   (1.0 / 6) * (rhogrid[GRID2 * (GRID * fx + (fy - 2)) + fz] -
						rhogrid[GRID2 * (GRID * fx + (fy + 2)) + fz]));
			}
		      else /* dim == 2 */
			{
			  forcegrid[GRID2 * (GRID * fx + fy) + fz] =
			    fac * ((4.0 / 3) * (rhogrid[GRID2 * (GRID * fx + fy) + (fz - 1)] -
						rhogrid[GRID2 * (GRID * fx + fy) + (fz + 1)]) -
				   (1.0 / 6) * (rhogrid[GRID2 * (GRID * fx + fy) + (fz - 2)] -
						rhogrid[GRID2 * (GRID * fx + fy) + (fz + 2)]));
			}
		    }
	    }

	  if(dim == 0)
	    pm_nonperiodic_transposeB(forcegrid, rhogrid);	/* compute the transpose of the potential field */

	  /* send the force components to the right processors */

	  for(level = 0; level < (1 << PTask); level++)	/* note: for level=0, target is the same task */
	    {
	      sendTask = ThisTask;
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
#pragma omp parallel for schedule(static) if(read_thr)
#endif
	  for(long k = 0; k < num_on_grid; k += 8)
	    {
	      const int pi = (part[k].partindex >> 3);
#ifdef PM_PLACEHIGHRESREGION
	      if(grnr == 1 && !(pmforce_is_particle_high_res(P[pi].Type, P[pi].Pos))) {continue;}
#endif
	      P[pi].GravPM[dim] += pm_nonperiodic_cic_readout_at(pi, k, grnr, to_slab_fac, localfield_data);
	    }
	}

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
  int task;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for(int t = 0; t < NTask; t++)
    for(int x = 0; x < (int) nslab_x; x++)
      for(int y = (int) first_slab_of_task[t]; y < (int) (first_slab_of_task[t] + slabs_per_task[t]); y++)
	for(int z = 0; z < GRID / 2; z++)
	  {
	    scratch[GRID / 2 * (first_slab_of_task[t] * nslab_x +
				x * slabs_per_task[t] + (y - first_slab_of_task[t])) + z] =
	      field[GRID2 * (GRID * x + y) + z];
	  }

  MPI_Datatype row = pm_nonperiodic_transpose_row_type();
  int ngrp;
  for(ngrp = 0; ngrp < (1 << PTask); ngrp++)
    {
      task = ThisTask ^ ngrp;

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

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for(int t = 0; t < NTask; t++)
    for(int x = 0; x < (int) nslab_x; x++)
      for(int y = (int) first_slab_of_task[t]; y < (int) (first_slab_of_task[t] + slabs_per_task[t]); y++)
	for(int z = 0; z < GRID / 2; z++)
	  {
	    field[GRID2 * (GRID * x + y) + z] =
	      scratch[GRID / 2 * (first_slab_of_task[t] * nslab_x +
				  x * slabs_per_task[t] + (y - first_slab_of_task[t])) + z];
	  }
}

#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
void pm_nonperiodic_transposeAz(fftw_real * field, fftw_real * scratch)
{
  if(nslab_x == 0) {return;}   /* no slab here: every partner skips this rank too, and there is nothing to pack or unpack */
  int task;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for(int t = 0; t < NTask; t++)
    for(int x = 0; x < (int) nslab_x; x++)
      for(int y = 0; y < GRID / 2; y++)
	for(int z = (int) first_slab_of_task[t]; z < (int) (first_slab_of_task[t] + slabs_per_task[t]); z++)
	  {
	    scratch[nslab_x * (first_slab_of_task[t] * GRID / 2 +
			       x * GRID / 2 + y) + (z - first_slab_of_task[t])] =
	      field[GRID2 * (GRID * x + y) + z];
	  }

  MPI_Datatype row = pm_nonperiodic_transpose_row_type();
  int ngrp;
  for(ngrp = 0; ngrp < (1 << PTask); ngrp++)
    {
      task = ThisTask ^ ngrp;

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

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for(int t = 0; t < NTask; t++)
    for(int x = 0; x < (int) nslab_x; x++)
      for(int y = 0; y < GRID / 2; y++)
	for(int z = (int) first_slab_of_task[t]; z < (int) (first_slab_of_task[t] + slabs_per_task[t]); z++)
	  {
	    field[GRID2 * (GRID * x + y) + z] =
	      scratch[nslab_x * (first_slab_of_task[t] * GRID / 2 +
				 x * GRID / 2 + y) + (z - first_slab_of_task[t])];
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
        if(P[pindex].Mass<=0) continue;

      slab_x = (int) (to_slab_fac * (P[pindex].Pos[0] - All.Corner[grnr][0]));
      slab_y = (int) (to_slab_fac * (P[pindex].Pos[1] - All.Corner[grnr][1]));
      slab_z = (int) (to_slab_fac * (P[pindex].Pos[2] - All.Corner[grnr][2]));

      dx = to_slab_fac * (P[pindex].Pos[0] - All.Corner[grnr][0]) - slab_x;
      dy = to_slab_fac * (P[pindex].Pos[1] - All.Corner[grnr][1]) - slab_y;
      dz = to_slab_fac * (P[pindex].Pos[2] - All.Corner[grnr][2]) - slab_z;

      localfield_d_data[part[i + 0].localindex] += P[pindex].Mass * (1.0 - dx) * (1.0 - dy) * (1.0 - dz);
      localfield_d_data[part[i + 1].localindex] += P[pindex].Mass * (1.0 - dx) * (1.0 - dy) * dz;
      localfield_d_data[part[i + 2].localindex] += P[pindex].Mass * (1.0 - dx) * dy * (1.0 - dz);
      localfield_d_data[part[i + 3].localindex] += P[pindex].Mass * (1.0 - dx) * dy * dz;
      localfield_d_data[part[i + 4].localindex] += P[pindex].Mass * (dx) * (1.0 - dy) * (1.0 - dz);
      localfield_d_data[part[i + 5].localindex] += P[pindex].Mass * (dx) * (1.0 - dy) * dz;
      localfield_d_data[part[i + 6].localindex] += P[pindex].Mass * (dx) * dy * (1.0 - dz);
      localfield_d_data[part[i + 7].localindex] += P[pindex].Mass * (dx) * dy * dz;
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
  if(n <= 1) {return;}
  const size_t size = n * s;

  int *tmp = (int *) mymalloc("int *tmp", size);

  /* Parallel 11-bit LSD radix sort directly on part[idx].globalindex for large arrays. */
  if(n >= 4096 && s == sizeof(int))
    {
      constexpr int RADIX_BITS = 11;
      constexpr int RADIX = 1 << RADIX_BITS;
      constexpr uint64_t MASK = (uint64_t) (RADIX - 1);
      const uint64_t max_key = (uint64_t) GRID * (uint64_t) GRID * (uint64_t) GRID2;
      int passes = 1;
      while((passes * RADIX_BITS < 64) && ((max_key >> (passes * RADIX_BITS)) != 0)) {passes++;}

      int nthreads = 1;
#ifdef _OPENMP
      if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n)) {nthreads = omp_get_max_threads();}
#endif
      std::vector<size_t> hist((size_t) nthreads * RADIX, 0);
      int *src = (int *) b;
      int *dst = tmp;

      for(int pass = 0; pass < passes; pass++)
        {
          const int shift = pass * RADIX_BITS;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
#endif
          {
            int tid = 0, nt = 1;
#ifdef _OPENMP
            tid = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
            const size_t lo = (n * (size_t) tid) / (size_t) nt;
            const size_t hi = (n * (size_t) (tid + 1)) / (size_t) nt;
            size_t *my_h = &hist[(size_t) tid * RADIX];
            memset(my_h, 0, RADIX * sizeof(size_t));
            for(size_t i = lo; i < hi; i++)
              {
                const uint64_t k = ((uint64_t) part[src[i]].globalindex >> shift) & MASK;
                my_h[k]++;
              }
#ifdef _OPENMP
#pragma omp barrier
#pragma omp single
#endif
            {
              size_t sum = 0;
              for(int bin = 0; bin < RADIX; bin++)
                {
                  for(int t = 0; t < nt; t++)
                    {
                      size_t c = hist[(size_t) t * RADIX + bin];
                      hist[(size_t) t * RADIX + bin] = sum;
                      sum += c;
                    }
                }
            }
            for(size_t i = lo; i < hi; i++)
              {
                const int idx = src[i];
                const uint64_t k = ((uint64_t) part[idx].globalindex >> shift) & MASK;
                dst[my_h[k]++] = idx;
              }
          }
          int *sw = src; src = dst; dst = sw;
        }
      if(src != (int *) b)
        {
          int *out = (int *) b;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(nthreads > 1)
#endif
          for(size_t i = 0; i < n; i++) {out[i] = src[i];}
        }
      myfree(tmp);
      return;
    }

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
  double dx, dy, dz;
  double fac, to_slab_fac;
  double re, im, acc_dim;
  int i, j, level, sendTask, recvTask;
  long flag, flagsum;
  int x, y, z, yl, zl, yr, zr, yll, zll, yrr, zrr, ip, dim;
  int xx, yy, zz, pindex;
  int slab_x, slab_y, slab_z;
  int slab_xx, slab_yy, slab_zz;
  int num_on_grid, num_field_points;
  int *localfield_count, *localfield_first, *localfield_offset, *localfield_recv;
  large_array_offset offset, *localfield_globalindex, *import_globalindex;
  d_fftw_real *localfield_d_data, *import_d_data;
  fftw_real *localfield_data, *import_data;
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


      /* now bin the local particle data onto the mesh list */

      for(i = 0; i < num_field_points; i++)
	localfield_d_data[i] = 0;

      for(i = 0; i < num_on_grid; i += 8)
	{
	  pindex = (part[i].partindex >> 3);
        if(P[pindex].Mass<=0) continue;

	  slab_x = (int) (to_slab_fac * (P[pindex].Pos[0] - All.Corner[grnr][0]));
	  slab_y = (int) (to_slab_fac * (P[pindex].Pos[1] - All.Corner[grnr][1]));
	  slab_z = (int) (to_slab_fac * (P[pindex].Pos[2] - All.Corner[grnr][2]));

	  dx = to_slab_fac * (P[pindex].Pos[0] - All.Corner[grnr][0]) - slab_x;
	  dy = to_slab_fac * (P[pindex].Pos[1] - All.Corner[grnr][1]) - slab_y;
	  dz = to_slab_fac * (P[pindex].Pos[2] - All.Corner[grnr][2]) - slab_z;

	  localfield_d_data[part[i + 0].localindex] += P[pindex].Mass * (1.0 - dx) * (1.0 - dy) * (1.0 - dz);
	  localfield_d_data[part[i + 1].localindex] += P[pindex].Mass * (1.0 - dx) * (1.0 - dy) * dz;
	  localfield_d_data[part[i + 2].localindex] += P[pindex].Mass * (1.0 - dx) * dy * (1.0 - dz);
	  localfield_d_data[part[i + 3].localindex] += P[pindex].Mass * (1.0 - dx) * dy * dz;
	  localfield_d_data[part[i + 4].localindex] += P[pindex].Mass * (dx) * (1.0 - dy) * (1.0 - dz);
	  localfield_d_data[part[i + 5].localindex] += P[pindex].Mass * (dx) * (1.0 - dy) * dz;
	  localfield_d_data[part[i + 6].localindex] += P[pindex].Mass * (dx) * dy * (1.0 - dz);
	  localfield_d_data[part[i + 7].localindex] += P[pindex].Mass * (dx) * dy * dz;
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

	      for(i = 0; i < localfield_recv[recvTask]; i++)
		{
		  /* determine offset in local FFT slab */
		  offset =
		    import_globalindex[i] -
		    first_slab_of_task[ThisTask] * GRID * ((large_array_offset) GRID2);

		  d_rhogrid[offset] += import_d_data[i];
		}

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

      for(y = 0; y < nslab_y; y++)
	for(x = 0; x < GRID; x++)
	  for(z = 0; z < GRID / 2 + 1; z++)
	    {
	      ip = GRID * (GRID / 2 + 1) * y + (GRID / 2 + 1) * x + z;

#ifdef DM_SCALARFIELD_SCREENING
	      if(phase == 1)
		{
		  re =
		    cmplx_re(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel_scalarfield[grnr][ip]) -
		    cmplx_im(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel_scalarfield[grnr][ip]);

		  im =
		    cmplx_re(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel_scalarfield[grnr][ip]) +
		    cmplx_im(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel_scalarfield[grnr][ip]);
		}
	      else
#endif
		{
		  re =
		    cmplx_re(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel[grnr][ip]) -
		    cmplx_im(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel[grnr][ip]);

		  im =
		    cmplx_re(fft_of_rhogrid[ip]) * cmplx_im(fft_of_kernel[grnr][ip]) +
		    cmplx_im(fft_of_rhogrid[ip]) * cmplx_re(fft_of_kernel[grnr][ip]);
		}

	      cmplx_re(fft_of_rhogrid[ip]) = re;
	      cmplx_im(fft_of_rhogrid[ip]) = im;
	    }

      /* get the potential by inverse FFT */
      fftw_execute(fft_inverse_plan);

      /* Now rhogrid holds the potential */

      /* get the force components by finite differencing the potential for each dimension, 
         and send back the results to the right CPUs */

      for(dim = 5; dim >= 0; dim--)	/* Calculate each component of the force. */
	{			/* we do the x component last, because for differencing the potential in the x-direction, we need to contruct the transpose */

	  if(dim == 2)
	    pm_nonperiodic_transposeA(rhogrid, tidal_workspace);	/* compute the transpose of the potential field */

	  if(dim == 1)
	    {
	      pm_nonperiodic_transposeB(rhogrid, tidal_workspace);
	      pm_nonperiodic_transposeAz(rhogrid, tidal_workspace);
	    }

	  if(dim == 0)
	    {
	      pm_nonperiodic_transposeBz(rhogrid, tidal_workspace);
	      pm_nonperiodic_transposeA(rhogrid, tidal_workspace);
	    }



	  for(xx = slabstart_x; xx < (slabstart_x + nslab_x); xx++)
	    if(xx >= 2 && xx < GRID / 2 - 2)
	      for(y = 2; y < GRID / 2 - 2; y++)
		for(z = 2; z < GRID / 2 - 2; z++)
		  {

		    x = xx - slabstart_x;

		    yrr = yll = yr = yl = y;
		    zrr = zll = zr = zl = z;

		    switch (dim)
		      {
		      case 0:
		      case 3:
			yr = y + 1;
			yl = y - 1;
			yrr = y + 2;
			yll = y - 2;
			break;
		      case 2:
		      case 1:
		      case 4:
			yr = y + 1;
			yl = y - 1;
			yrr = y + 2;
			yll = y - 2;
			zr = z + 1;
			zl = z - 1;
			zrr = z + 2;
			zll = z - 2;
			break;
		      case 5:
			zr = z + 1;
			zl = z - 1;
			zrr = z + 2;
			zll = z - 2;
			break;
		      }



		    if(dim == 0)
		      {
			forcegrid[GRID / 2 * (x + y * nslab_x) + z] =
			  -2.0 * GRID / All.TotalMeshSize[grnr] *
			  (rhogrid[GRID / 2 * (x + yl * nslab_x) + z] +
			   rhogrid[GRID / 2 * (x + yr * nslab_x) + z] -
			   2.0 * rhogrid[GRID / 2 * (x + y * nslab_x) + z]) * fac;

		      }
		    if(dim == 1)
		      {
			forcegrid[nslab_x * (y + z * GRID / 2) + x] =
			  -0.5 * fac * GRID / All.TotalMeshSize[grnr] *
			  (rhogrid[nslab_x * (yl + zl * GRID / 2) + x] +
			   rhogrid[nslab_x * (yr + zr * GRID / 2) + x] -
			   rhogrid[nslab_x * (yl + zr * GRID / 2) + x] -
			   rhogrid[nslab_x * (yr + zl * GRID / 2) + x]);
		      }

		    if(dim == 2)
		      {
			forcegrid[GRID / 2 * (x + y * nslab_x) + z] =
			  -0.5 * fac * GRID / All.TotalMeshSize[grnr] *
			  (rhogrid[GRID / 2 * (x + yl * nslab_x) + zl] +
			   rhogrid[GRID / 2 * (x + yr * nslab_x) + zr] -
			   rhogrid[GRID / 2 * (x + yl * nslab_x) + zr] -
			   rhogrid[GRID / 2 * (x + yr * nslab_x) + zl]);
		      }

		    if(dim == 3)
		      {
			forcegrid[GRID2 * (GRID * x + y) + z] =
			  -2.0 * GRID / All.TotalMeshSize[grnr] * (rhogrid[GRID2 * (GRID * x + yl) + zl] +
								   rhogrid[GRID2 * (GRID * x + yr) + zr] -
								   2.0 * rhogrid[GRID2 * (GRID * x + y) +
										 z]) * fac;
		      }
		    if(dim == 4)
		      {
			forcegrid[GRID2 * (y + x * GRID) + z] =
			  -0.5 * fac * GRID / All.TotalMeshSize[grnr] *
			  (rhogrid[GRID2 * (yl + x * GRID) + zl] + rhogrid[GRID2 * (yr + x * GRID) + zr] -
			   rhogrid[GRID2 * (yl + x * GRID) + zr] - rhogrid[GRID2 * (yr + x * GRID) + zl]);


		      }
		    if(dim == 5)
		      {
			forcegrid[GRID2 * (GRID * x + y) + z] =
			  -2.0 * GRID / All.TotalMeshSize[grnr] * (rhogrid[GRID2 * (GRID * x + yl) + zl] +
								   rhogrid[GRID2 * (GRID * x + yr) + zr] -
								   2.0 * rhogrid[GRID2 * (GRID * x + y) +
										 z]) * fac;
		      }





		  }

	  if((dim == 0) || (dim == 2))
	    pm_nonperiodic_transposeB(forcegrid, tidal_workspace);	/* compute the transpose of the potential field */

	  if(dim == 1)
	    pm_nonperiodic_transposeBz(forcegrid, tidal_workspace);	/* compute the transpose of the potential field */

	  /* send the force components to the right processors */

	  for(level = 0; level < (1 << PTask); level++)	/* note: for level=0, target is the same task */
	    {
	      sendTask = ThisTask;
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

		  for(i = 0; i < localfield_recv[recvTask]; i++)
		    {
		      /* determine offset in local FFT slab */
		      offset =
			import_globalindex[i] -
			first_slab_of_task[ThisTask] * GRID * ((large_array_offset) GRID2);
		      import_data[i] = forcegrid[offset];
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


	  /* read out the forces, which all have been assembled in localfield_data */

	  for(i = 0, j = 0; i < NumPart; i++)
	    {
#ifdef DM_SCALARFIELD_SCREENING
	      if(phase == 1)
		if(P[i].Type == 0)	/* baryons don't get an extra scalar force */
		  continue;
#endif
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

	      acc_dim =
		+localfield_data[part[j + 0].localindex] * (1.0 - dx) * (1.0 - dy) * (1.0 - dz)
		+ localfield_data[part[j + 1].localindex] * (1.0 - dx) * (1.0 - dy) * dz
		+ localfield_data[part[j + 2].localindex] * (1.0 - dx) * dy * (1.0 - dz)
		+ localfield_data[part[j + 3].localindex] * (1.0 - dx) * dy * dz
		+ localfield_data[part[j + 4].localindex] * (dx) * (1.0 - dy) * (1.0 - dz)
		+ localfield_data[part[j + 5].localindex] * (dx) * (1.0 - dy) * dz
		+ localfield_data[part[j + 6].localindex] * (dx) * dy * (1.0 - dz)
		+ localfield_data[part[j + 7].localindex] * (dx) * dy * dz;

	      if(dim == 0)
		{
		  P[i].tidal_tensorpsPM[0][0] += acc_dim;
		}
	      if(dim == 1)
		{
		  P[i].tidal_tensorpsPM[0][1] += acc_dim;
		}
	      if(dim == 2)
		{
		  P[i].tidal_tensorpsPM[0][2] += acc_dim;
		}
	      if(dim == 3)
		{
		  P[i].tidal_tensorpsPM[1][1] += acc_dim;
		}
	      if(dim == 4)
		{
		  P[i].tidal_tensorpsPM[1][2] += acc_dim;
		}
	      if(dim == 5)
		{
		  P[i].tidal_tensorpsPM[2][2] += acc_dim;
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

  pm_init_nonperiodic_allocate();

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
        if(P[pindex].Mass<=0) continue;

      slab_x = (int) (to_slab_fac * (P[pindex].Pos[0] - All.Corner[grnr][0]));
      slab_y = (int) (to_slab_fac * (P[pindex].Pos[1] - All.Corner[grnr][1]));
      slab_z = (int) (to_slab_fac * (P[pindex].Pos[2] - All.Corner[grnr][2]));

      dx = to_slab_fac * (P[pindex].Pos[0] - All.Corner[grnr][0]) - slab_x;
      dy = to_slab_fac * (P[pindex].Pos[1] - All.Corner[grnr][1]) - slab_y;
      dz = to_slab_fac * (P[pindex].Pos[2] - All.Corner[grnr][2]) - slab_z;

      localfield_d_data[part[i + 0].localindex] += P[pindex].Mass * (1.0 - dx) * (1.0 - dy) * (1.0 - dz);
      localfield_d_data[part[i + 1].localindex] += P[pindex].Mass * (1.0 - dx) * (1.0 - dy) * dz;
      localfield_d_data[part[i + 2].localindex] += P[pindex].Mass * (1.0 - dx) * dy * (1.0 - dz);
      localfield_d_data[part[i + 3].localindex] += P[pindex].Mass * (1.0 - dx) * dy * dz;
      localfield_d_data[part[i + 4].localindex] += P[pindex].Mass * (dx) * (1.0 - dy) * (1.0 - dz);
      localfield_d_data[part[i + 5].localindex] += P[pindex].Mass * (dx) * (1.0 - dy) * dz;
      localfield_d_data[part[i + 6].localindex] += P[pindex].Mass * (dx) * dy * (1.0 - dz);
      localfield_d_data[part[i + 7].localindex] += P[pindex].Mass * (dx) * dy * dz;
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
	  if(component == 0)
	    {
	      cmplx_re(fft_of_rhogrid[ip]) *= kx * kx;
	      cmplx_im(fft_of_rhogrid[ip]) *= kx * kx;
	    }
	  if(component == 1)
	    {
	      cmplx_re(fft_of_rhogrid[ip]) *= kx * ky;
	      cmplx_im(fft_of_rhogrid[ip]) *= kx * ky;
	    }
	  if(component == 2)
	    {
	      cmplx_re(fft_of_rhogrid[ip]) *= kx * kz;
	      cmplx_im(fft_of_rhogrid[ip]) *= kx * kz;
	    }
	  if(component == 3)
	    {
	      cmplx_re(fft_of_rhogrid[ip]) *= ky * ky;
	      cmplx_im(fft_of_rhogrid[ip]) *= ky * ky;
	    }
	  if(component == 4)
	    {
	      cmplx_re(fft_of_rhogrid[ip]) *= ky * kz;
	      cmplx_im(fft_of_rhogrid[ip]) *= ky * kz;
	    }
	  if(component == 5)
	    {
	      /*FORCE TEST - this calculates F_z by pulling down -i k_z, later on this is compared to the trilinear interpolation
	         i k_z comes from the FFTW backward transformation and -1 because the force is given by the negative gradient */

	      /*
	         double rep, imp;
	         rep = fft_of_rhogrid[ip].re;
	         imp = fft_of_rhogrid[ip].im;               

	         fft_of_rhogrid[ip].re = smth*imp*kz * All.TotalMeshSize[grnr] / (2*M_PI);
	         fft_of_rhogrid[ip].im = -smth*rep*kz * All.TotalMeshSize[grnr] / (2*M_PI);
	       */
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
      if(component == 0)
	{
	  P[i].tidal_tensorpsPM[0][0] += tidal;
	}
      if(component == 1)
	{
	  P[i].tidal_tensorpsPM[0][1] += tidal;
	}
      if(component == 2)
	{
	  P[i].tidal_tensorpsPM[0][2] += tidal;
	}
      if(component == 3)
	{
	  P[i].tidal_tensorpsPM[1][1] += tidal;
	}
      if(component == 4)
	{
	  P[i].tidal_tensorpsPM[1][2] += tidal;
	}
      if(component == 5)
	{
	  P[i].tidal_tensorpsPM[2][2] += tidal;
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
