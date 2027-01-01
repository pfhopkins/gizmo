#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <climits>
#include <float.h>
#include <vector>
#include <algorithm>
#include <unordered_map>
#include <Kokkos_Core.hpp>
#include "../declarations/gpu_all_mirror.h"  /* MUST precede allvars.h: device-side All reads go to this file's mirror */
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../system/gpu_particles_arena.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "../mesh/kernel.h"
#include "../mesh/neighbor_list.h"
#include "../mesh/sfc_tiles.h"
#include "../mesh/ghost_writeback.h"
#include "compute_finitevol_faces_functions.h"
#include "reconstruct_face_states.h"
#include "hydro_corridor.h"

/*! \file mg_gradient_correction.cc
 *  \brief Modified-gradient (MG) method for exact div(B)=0 correction.
 *
 *  Implements Tu, Wang, Gao & Tang (2026), arXiv:2603.04077. The discrete divergence
 *  of cell i is the face sum b_i = sum_j (1/2)(B'_i + B'_j).A_ij, with B' the linear
 *  extrapolation of the (once-limited) cell gradients to the face midpoint. Shifting
 *  both face states by (c_j - c_i) kappa_ij A_ij (along the face area vector only)
 *  changes that face's term by (c_j - c_i) kappa_ij |A_ij|^2, so b = 0 on every cell is
 *  the graph-Laplacian system  R c = b  over all gas cells. kappa = r^2/8 (Tu et al.), or
 *  under MHD_MODIFIED_GRADIENT_RELATIVE_FIELD_WEIGHT the normalised pair field scale
 *  squared plus a floor (mg_face_shift_factor in core/proto.h, the one definition every consumer uses).
 *
 *  This module:
 *    1) assembles R and b over every local gas cell (the graph must be complete: on
 *       an MG step the hydro corridor imports every gas cell's neighbourhood);
 *    2) checks R is symmetric, labels its connected pieces (each has one constant null
 *       mode), checks b sums to roundoff on every piece, and skips pieces whose b is
 *       already at roundoff relative to their face-flux scale;
 *    3) fixes one unknown per piece at zero and solves the now definite system. The
 *       fixed (anchor) row is the one with the largest diagonal: the coefficients can span
 *       tens of orders of magnitude, and an anchor among small-diagonal rows gives the
 *       large-diagonal rows a common offset in c far above their face differences, which
 *       then lose precision. c is used only through differences across faces, so the
 *       choice of anchor never enters the physics;
 *    4) checks the true residual of R c = b: a solve that misses the tolerance is
 *       still applied if it lowers the residual (less accuracy, not a broken state);
 *       otherwise the coefficients and pieces of the last accepted solve are kept and
 *       the step proceeds as one without the solve. Either way a warning is printed.
 *  c_i is stored in CellP[i].MG_cgcoeff (with its piece in CellP[i].MG_piece_token) for the
 *  face reconstruction in hydro and for the constrained-gradient correction on steps
 *  without the solve.
 *
 *  Where the work runs: everything that walks the faces (the coefficients, the symmetry
 *  check, the solver's matrix arrays, the true residual) runs in parallel on the device
 *  over the physical graph -- every kept face of every local row, sorted by global column.
 *  The piece labelling, the per-piece sums and the exchanges with other tasks run on the
 *  host, reading per-row values and the cross-task faces only. The face loops are one
 *  thread per row: an MG step spans every gas cell, so there are always as many rows as
 *  cells (about a million per task in a large run) against a few tens of faces per row,
 *  and a row walked in order by one thread sums exactly as the serial loop does.
 */
/*
 * This file was written by Phil Hopkins (phopkins@caltech.edu) for GIZMO,
 * based on the method described in Tu, Wang, Gao & Tang (2026), arXiv:2603.04077.
 */

#ifdef MHD_MODIFIED_GRADIENT

#include "../mesh/gpu_neighbor_list.h"   /* gpu_build_symmetric_neighbor_list, gizmo_sym_neighbor_list_device */

#if !defined(MHD_MODIFIED_GRADIENT_CG_ONLY) && !defined(MHD_MODIFIED_GRADIENT_USE_PARDISO)
#include "HYPRE.h"
#include "HYPRE_IJ_mv.h"
#include "HYPRE_parcsr_ls.h"
#include "HYPRE_krylov.h"
#if defined(HYPRE_USING_CUDA) || defined(HYPRE_USING_HIP)
#define MG_HYPRE_ON_DEVICE   /* a GPU-built HYPRE takes every array it is handed in device memory */
#endif
#endif

#ifdef MHD_MODIFIED_GRADIENT_USE_PARDISO
#include <mkl.h>
#include <mkl_pardiso.h>
#endif

#define MG_CG_MAX_ITER 500
#define MG_CG_TOL 1.0e-10  /* relative-residual tolerance of the solve: tighter values sit below the roundoff
                              floor of the divB-flux right-hand side, so converged solves would never meet them */
#define MG_NOISE_FLOOR 1.0e-10                /* a piece whose ||b|| is below this fraction of its face-flux scale ||s|| is already divergence-free to roundoff: c = 0 there, no solve */
#define MG_RHS_IMBALANCE_STRUCTURAL 1.0e-6    /* |sum b| / sum s on a piece beyond this is not roundoff: the graph or the face fluxes are not antisymmetric */
#define MG_SYMMETRY_TOL 1.0e-12               /* both rows of a face compute its coefficient from the same expression */
#define MG_REPLICATED_PIECE_GRAPH_MAX_BYTES (64LL << 20) /* above this the cross-rank piece graph is resolved by label propagation instead of being gathered everywhere */
#if !defined(MHD_MODIFIED_GRADIENT_CG_ONLY) && !defined(MHD_MODIFIED_GRADIENT_USE_PARDISO) && !defined(MG_HYPRE_ON_DEVICE) && defined(HYPRE_RELEASE_NUMBER) && (HYPRE_RELEASE_NUMBER >= 30000)
#define MG_KEEP_AMG_HIERARCHY   /* host HYPRE 3.0 or later (HYPRE_BoomerAMGSetSetupType): the AMG hierarchy is kept between solves while the cells stay in their slots */
#endif
#define MG_AMG_MAX_REUSES 10          /* solves on one kept hierarchy before it is rebuilt */
#define MG_HOST_HYPRE_TOL_FACTOR 0.2  /* a host HYPRE solve runs to this fraction of MG_CG_TOL: HYPRE's residual is not the true one, and with aggressive coarsening a solve stops close to its tolerance */
#define MG_AMG_REUSED_MAX_ITER_FACTOR 2 /* ... and stops at this many times the iterations of the solve that built it: a setup costs about two solves */

/* ==================================================================================== */
/* Storage                                                                                */
/* ==================================================================================== */

struct mg_row_data {
    double Rdiag;        /* sum_j Qnorm2_ij over all faces */
    double rhs;          /* b_i: face sum of (1/2)(B'_i+B'_j).A_ij */
    double flux_scale;   /* s_i: face sum of (1/2)(|B'_i|+|B'_j|)|A_ij|, the scale b_i is roundoff against */
    long long piece;     /* connected piece label (identity, and the task that reduces the piece): its smallest global row id */
    long long anchor;    /* the piece's anchor row (global id), whose unknown is fixed at zero */
};

static struct mg_row_data *MG_Rows = NULL;
static std::vector<long long> MG_TaskRowOffsets;  /* global row id of task t's row 0 */
static std::vector<char> MG_RowSolved;            /* 1 = unknown solved for; 0 = c fixed at 0 (a piece's anchor, an isolated cell, or a piece below the noise floor) */
static std::vector<double> MG_RhsSolved;          /* b on solved rows, 0 elsewhere */
static std::vector<char> MG_RowInSolvedPiece;     /* 1 = the row's piece is above the noise floor (its residual is judged) */

/* The physical graph and row scalars on the device: for each local row i, its kept faces in
   [MGd_off[i], MGd_off[i+1]), as (global column, Qnorm2) sorted by column, plus persistent
   device row vectors so HYPRE insertion, connected components, piece reductions, residual
   judgement, and solution commit stay resident in HBM without per-phase host bounces. */
static long long *MGd_off = NULL, *MGd_col = NULL;
static double *MGd_q = NULL;
static double *MGd_rdiag = NULL, *MGd_rhs = NULL, *MGd_s = NULL;
static char *MGd_solved = NULL, *MGd_in_solved_piece = NULL;
static double *MGd_diag = NULL;
static long long *MGd_anchor = NULL, *MGd_piece = NULL;
#if defined(MG_HYPRE_ON_DEVICE)
static HYPRE_Real *MGd_rhs_solved = NULL;
#endif
static int *MGd_xch_send_indices = NULL;
static long long *MGd_request_col = NULL;
static int MG_HostRowsPopulated = 0;

/* Local non-trivial piece classification (edge-less rows have MGd_off[i+1]==MGd_off[i] and are
   handled element-wise without entering the piece exchange). When MG_FastSinglePiece is 1,
   every row with >=1 face belongs to MG_SinglePieceLabel (0 or 1 non-trivial piece on this rank). */
static int MG_FastSinglePiece = 0;
static long long MG_SinglePieceLabel = -1;
static long long MG_SinglePieceAnchor = -1;
static std::vector<long long> MG_LocalPieceLabels;
static std::vector<int> MG_RowPieceSlot;          /* slot in [0, MG_LocalPieceLabels.size()) for non-trivial rows, -1 for edge-less */
static std::vector<int> MG_LocalRoot;             /* local CC root in [0, N_gas) */
static std::vector<unsigned char> MG_HasEdge;     /* 1 iff MGd_off[i+1] > MGd_off[i] */
static std::vector<long long> MG_RootToPiece;     /* local CC root -> global piece label (-1 if self) */
/* Each row's cross-task faces, on the host, in the physical graph's order: what the
   labelling, the symmetry check across tasks and the exchanges need. */
static std::vector<long long> MG_RemoteOff, MG_RemoteCol;
static std::vector<double> MG_RemoteQ;
/* BoomerAMG builds its hierarchy (coarse grids, interpolation, coarse matrices) from the matrix, but its finest level always
   uses the matrix it is handed, so a hierarchy built for an earlier matrix of the same rows is still a valid preconditioner:
   the solve still converges against the current matrix, it may only need more iterations. It needs the same row partition
   (gas count per task) to be usable at all, and the same cell in each row to be a good one. On the host the hierarchy of a fresh
   solve that met the tolerance is kept and later solves skip the setup while: no task has noted a gas cell changing slots (mg_note_gas_slots_changed),
   the gas count and the solved rows are the same on every task, and fewer than MG_AMG_MAX_REUSES solves used it. A device
   HYPRE's l1-Jacobi smoother stores matrix data at setup, so it builds every solve. */
static int MG_LastSolveReusedAMG = 0;   /* the last backend solve ran on a kept hierarchy (same on every task) */
#ifdef MG_KEEP_AMG_HIERARCHY
static HYPRE_Solver MG_KeptAMG = NULL;
static int MG_KeptAMG_NGas = -1, MG_KeptAMG_Reuses = 0, MG_KeptAMG_BuildIterations = 0, MG_KeptAMG_Stale = 0;
static std::vector<char> MG_KeptAMG_Solved;   /* MG_RowSolved of that solve */
static void mg_release_kept_amg_hierarchy(void)   /* collective: every task calls it together */
{
    if(MG_KeptAMG) {HYPRE_BoomerAMGDestroy(MG_KeptAMG); MG_KeptAMG = NULL;}
    MG_KeptAMG_Solved.clear(); MG_KeptAMG_Solved.shrink_to_fit(); MG_KeptAMG_Stale = 0;
}
#endif
void mg_note_gas_slots_changed(void)
{
#ifdef MG_KEEP_AMG_HIERARCHY
    if(MG_KeptAMG) {MG_KeptAMG_Stale = 1;}   /* freed at the next collective point: freeing may involve a communicator */
#endif
}
void mg_free_kept_amg_hierarchy(int only_if_stale)
{
#ifdef MG_KEEP_AMG_HIERARCHY
    if(!MG_KeptAMG) {return;}   /* the same on every task: it is kept and freed only together */
    int stale = MG_KeptAMG_Stale, any_stale = 1;
    if(only_if_stale) {MPI_Allreduce(&stale, &any_stale, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);}
    if(any_stale) {mg_release_kept_amg_hierarchy();}
#else
    (void) only_if_stale;
#endif
}

#if defined(MHD_MODIFIED_GRADIENT_CG_ONLY) || defined(MHD_MODIFIED_GRADIENT_USE_PARDISO)
/* host copy of the physical graph for the solvers that run on the host */
static std::vector<long long> MG_HostOff, MG_HostCol;
static std::vector<double> MG_HostQ;
#endif

static inline long long mg_global_row(int task, int index) {return MG_TaskRowOffsets[task] + (long long)index;}
static inline int mg_row_owner(long long global_row)
{
    return (int)(std::upper_bound(MG_TaskRowOffsets.begin(), MG_TaskRowOffsets.end(), global_row) - MG_TaskRowOffsets.begin()) - 1;
}
#if defined(MHD_MODIFIED_GRADIENT_CG_ONLY) || defined(MHD_MODIFIED_GRADIENT_USE_PARDISO)
/* the anchor unknown of a piece is fixed at zero, so its column drops out of the other rows (HYPRE gets the same from mg_build_insertion) */
static inline bool mg_column_kept(int i, long long global_col) {return global_col != MG_Rows[i].anchor;}
#endif

/* Device allocations report exhaustion by returning NULL; the flag is checked collectively. The
   bytes asked for in the current phase are kept for the warning when one fails. */
static int MG_DeviceAllocFailed = 0;
static double MG_DeviceBytesRequested = 0;
template<class T> static T *mg_device_alloc(size_t n, const char *label)
{
    MG_DeviceBytesRequested += (double) DMAX(n, (size_t)1) * sizeof(T);
    T *p = (T *) gizmo_gpu_alloc_device(DMAX(n, (size_t)1) * sizeof(T), label);
    if(!p) {MG_DeviceAllocFailed = 1;}
    return p;
}
template<class T> static void mg_device_free(T *&p) {gizmo_gpu_free_device((void *) p); p = NULL;}
/* Caller MUST have executed a Kokkos::fence() after the last kernel reading p before calling this. */
template<class T> static void mg_device_free_unfenced(T *&p) {gizmo_gpu_free_device_unfenced((void *) p); p = NULL;}

static inline int mg_particle_storage_is_device_resident(void)
{
    return (gizmo_particle_storage_device_reads_in_place() && !gizmo_particle_storage_is_host_resident()) ? 1 : 0;
}

/* Single shared device-pipeline eligibility gate across all-gas CSR, device solve/residual, and commit. */
static inline bool mg_use_device_pipeline(void)
{
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    return mg_particle_storage_is_device_resident()
        && !gizmo_gpu_default_space_is_host()
        && (!gizmo_gpu_memory_is_host_coherent() || gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, N_gas));
#else
    return false;
#endif
}

/* Compensated double-double arithmetic for parallel GPU/OpenMP piece sum reductions.
 * Uses Knuth TwoSum with FP contraction disabled so FMA never defeats error recovery. */
struct MgDD {
    double hi;
    double lo;
};

KOKKOS_INLINE_FUNCTION MgDD mg_dd_add(MgDD a, double b)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const double s = a.hi + b;
    const double v = s - a.hi;
    const double e = (a.hi - (s - v)) + (b - v);
    const double lo = a.lo + e;
    const double hi = s + lo;
    return {hi, lo - (hi - s)};
}

KOKKOS_INLINE_FUNCTION MgDD mg_dd_combine(MgDD a, MgDD b)
{
    MgDD r = mg_dd_add(a, b.hi);
    return mg_dd_add(r, b.lo);
}

struct MgSinglePieceNorms {
    MgDD sum_b;
    MgDD sum_s;
    MgDD sum_b2;
    MgDD sum_s2;
    double count;
    long long nonfinite;

    KOKKOS_INLINE_FUNCTION void init() {
        sum_b = {0.0, 0.0}; sum_s = {0.0, 0.0}; sum_b2 = {0.0, 0.0}; sum_s2 = {0.0, 0.0};
        count = 0.0; nonfinite = 0;
    }
    KOKKOS_INLINE_FUNCTION void operator+=(const MgSinglePieceNorms &rhs) {
        sum_b = mg_dd_combine(sum_b, rhs.sum_b);
        sum_s = mg_dd_combine(sum_s, rhs.sum_s);
        sum_b2 = mg_dd_combine(sum_b2, rhs.sum_b2);
        sum_s2 = mg_dd_combine(sum_s2, rhs.sum_s2);
        count += rhs.count;
        nonfinite += rhs.nonfinite;
    }
};

struct MgJudgeAccum {
    double sum_r2, sum_b2, sum_s2, sum_corr2;
    double max_M, max_M0;
    long long unexplained;

    KOKKOS_INLINE_FUNCTION void init() {
        sum_r2 = sum_b2 = sum_s2 = sum_corr2 = 0.0;
        max_M = max_M0 = 0.0;
        unexplained = 0;
    }
    KOKKOS_INLINE_FUNCTION void operator+=(const MgJudgeAccum &rhs) {
        sum_r2 += rhs.sum_r2; sum_b2 += rhs.sum_b2; sum_s2 += rhs.sum_s2; sum_corr2 += rhs.sum_corr2;
        if(rhs.max_M > max_M) {max_M = rhs.max_M;}
        if(rhs.max_M0 > max_M0) {max_M0 = rhs.max_M0;}
        unexplained += rhs.unexplained;
    }
};

namespace Kokkos {
template<>
struct reduction_identity<MgSinglePieceNorms> {
    KOKKOS_FORCEINLINE_FUNCTION static MgSinglePieceNorms sum() {
        MgSinglePieceNorms z; z.init(); return z;
    }
};
template<>
struct reduction_identity<MgJudgeAccum> {
    KOKKOS_FORCEINLINE_FUNCTION static MgJudgeAccum sum() {
        MgJudgeAccum z; z.init(); return z;
    }
};
}

/* first index in [a, b) whose column is not below `key` */
KOKKOS_INLINE_FUNCTION long long mg_lower_bound(const long long *col, long long a, long long b, long long key)
{
    while(a < b) {long long m = a + (b - a) / 2; if(col[m] < key) {a = m + 1;} else {b = m;}}
    return a;
}

/* Each row of the physical graph holds its faces to cells on this task first, then those to
   other tasks, each part ascending by global column: the one order every sum over a row's faces
   runs in. */
KOKKOS_INLINE_FUNCTION bool mg_column_is_local(long long c, long long first_local, long long end_local) {return (c >= first_local) && (c < end_local);}
KOKKOS_INLINE_FUNCTION bool mg_face_precedes(long long c1, long long c2, long long first_local, long long end_local)
{
    bool l1 = mg_column_is_local(c1, first_local, end_local), l2 = mg_column_is_local(c2, first_local, end_local);
    return (l1 != l2) ? l1 : (c1 < c2);
}
/* the end of a row's faces to cells on this task: its first other-task face, or b */
KOKKOS_INLINE_FUNCTION long long mg_local_end(const long long *col, long long a, long long b, long long first_local, long long end_local)
{
    while(a < b) {long long m = a + (b - a) / 2; if(mg_column_is_local(col[m], first_local, end_local)) {a = m + 1;} else {b = m;}}
    return a;
}
/* A row's faces put into summation order (this task's columns first, each part ascending), each coefficient moving with its
   column. Rows hold a few tens of faces, where insertion sort is fastest; a cell with thousands of faces would cost k^2 steps
   on its one thread and hold every task at the next collective, so a long row is heapsorted in place instead (k log k, no
   recursion, no scratch) and needs no second level of parallelism. Columns are unique within a row: both give the same order. */
#define MG_ROW_HEAPSORT_MIN_FACES 64
KOKKOS_INLINE_FUNCTION void mg_row_sift_down(long long *col, double *q, long long root, long long n, long long first_local, long long end_local)
{
    while(2 * root + 1 < n) {
        long long child = 2 * root + 1;
        if(child + 1 < n && mg_face_precedes(col[child], col[child + 1], first_local, end_local)) {child++;}
        if(!mg_face_precedes(col[root], col[child], first_local, end_local)) {return;}
        long long tc = col[root]; col[root] = col[child]; col[child] = tc;
        double tq = q[root]; q[root] = q[child]; q[child] = tq;
        root = child;
    }
}
KOKKOS_INLINE_FUNCTION void mg_sort_row(long long *col, double *q, long long n, long long first_local, long long end_local)
{
    if(n < MG_ROW_HEAPSORT_MIN_FACES) {
        for(long long a = 1; a < n; a++) {
            long long c = col[a]; double qa = q[a]; long long b = a - 1;
            while(b >= 0 && mg_face_precedes(c, col[b], first_local, end_local)) {col[b+1] = col[b]; q[b+1] = q[b]; b--;}
            col[b+1] = c; q[b+1] = qa;
        }
        return;
    }
    for(long long root = n / 2 - 1; root >= 0; root--) {mg_row_sift_down(col, q, root, n, first_local, end_local);}
    for(long long last = n - 1; last > 0; last--) {
        long long tc = col[0]; col[0] = col[last]; col[last] = tc;
        double tq = q[0]; q[0] = q[last]; q[last] = tq;
        mg_row_sift_down(col, q, 0, last, first_local, end_local);
    }
}


/* ==================================================================================== */
/* Values of remote neighbours: each task fetches, for every other-task row its faces    */
/* reach, a value its owner holds for that row (piece labels, solution components).      */
/* ==================================================================================== */

static int *mg_xch_send_counts = NULL, *mg_xch_recv_counts = NULL, *mg_xch_send_offsets = NULL, *mg_xch_recv_offsets = NULL;
static int *mg_xch_send_indices = NULL;   /* local rows other tasks asked for, grouped by task */
static int mg_xch_n_recv = 0, mg_xch_n_send = 0;
static std::vector<long long> MG_RequestCol;    /* every other-task row this task's faces reach, ascending (so grouped by task) */
static std::vector<double> MG_ExchangeValues;   /* received values, one per MG_RequestCol entry */
static std::vector<int> MG_RemoteSlot;          /* each cross-task face's place in MG_ExchangeValues */

static inline int mg_request_slot(long long global_col)
{
    return (int)(std::lower_bound(MG_RequestCol.begin(), MG_RequestCol.end(), global_col) - MG_RequestCol.begin());
}

static void mg_setup_exchange(void)
{
    MG_RequestCol.assign(MG_RemoteCol.begin(), MG_RemoteCol.end());
    std::sort(MG_RequestCol.begin(), MG_RequestCol.end());
    MG_RequestCol.erase(std::unique(MG_RequestCol.begin(), MG_RequestCol.end()), MG_RequestCol.end());
    mg_xch_send_counts = (int *) calloc(NTask, sizeof(int)); mg_xch_recv_counts = (int *) calloc(NTask, sizeof(int));
    mg_xch_send_offsets = (int *) calloc(NTask, sizeof(int)); mg_xch_recv_offsets = (int *) calloc(NTask, sizeof(int));
    std::vector<int> requested((size_t)DMAX(MG_RequestCol.size(), (size_t)1));
    for(size_t k = 0; k < MG_RequestCol.size(); k++) {
        int owner = mg_row_owner(MG_RequestCol[k]);
        mg_xch_recv_counts[owner]++;
        requested[k] = (int)(MG_RequestCol[k] - MG_TaskRowOffsets[owner]);
    }
    MPI_Alltoall(mg_xch_recv_counts, 1, MPI_INT, mg_xch_send_counts, 1, MPI_INT, MPI_COMM_WORLD);
    mg_xch_n_recv = mg_xch_n_send = 0;
    for(int t = 0; t < NTask; t++) {
        mg_xch_recv_offsets[t] = mg_xch_n_recv; mg_xch_send_offsets[t] = mg_xch_n_send;
        mg_xch_n_recv += mg_xch_recv_counts[t]; mg_xch_n_send += mg_xch_send_counts[t];
    }
    mg_xch_send_indices = (int *) malloc((size_t)DMAX(mg_xch_n_send, 1) * sizeof(int));
    MPI_Alltoallv(requested.data(), mg_xch_recv_counts, mg_xch_recv_offsets, MPI_INT,
                  mg_xch_send_indices, mg_xch_send_counts, mg_xch_send_offsets, MPI_INT, MPI_COMM_WORLD);
    MG_ExchangeValues.assign((size_t)DMAX(mg_xch_n_recv, 1), 0.0);
    MG_RemoteSlot.resize(MG_RemoteCol.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(MG_RemoteCol.size() >= 4096)
#endif
    for(size_t e = 0; e < MG_RemoteCol.size(); e++) {MG_RemoteSlot[e] = mg_request_slot(MG_RemoteCol[e]);}
    if(mg_xch_n_send > 0) {
        MGd_xch_send_indices = (int *) gizmo_gpu_alloc_device((size_t)mg_xch_n_send * sizeof(int), "mg_xch_send_idx");
        if(MGd_xch_send_indices) {
            gizmo_gpu_copy_to_device(MGd_xch_send_indices, mg_xch_send_indices, (size_t)mg_xch_n_send * sizeof(int));
        }
    }
    if(!MG_RequestCol.empty()) {
        MGd_request_col = (long long *) gizmo_gpu_alloc_device(MG_RequestCol.size() * sizeof(long long), "mg_xch_req_col");
        if(MGd_request_col) {
            gizmo_gpu_copy_to_device(MGd_request_col, MG_RequestCol.data(), MG_RequestCol.size() * sizeof(long long));
        }
    }
}

#ifdef MHD_MODIFIED_GRADIENT_CG_ONLY
static void mg_exchange_values(const double *local_values)
{
    std::vector<double> send((size_t)DMAX(mg_xch_n_send, 1));
    for(int k = 0; k < mg_xch_n_send; k++) {send[k] = local_values[mg_xch_send_indices[k]];}
    MPI_Alltoallv(send.data(), mg_xch_send_counts, mg_xch_send_offsets, MPI_DOUBLE,
                  MG_ExchangeValues.data(), mg_xch_recv_counts, mg_xch_recv_offsets, MPI_DOUBLE, MPI_COMM_WORLD);
}
#endif

static void mg_exchange_values_device(const double *d_local, double *d_remote)
{
    const Kokkos::DefaultExecutionSpace exec;
    std::vector<double> send((size_t)DMAX(mg_xch_n_send, 1));
    if(mg_xch_n_send > 0) {
        double *d_send = mg_device_alloc<double>((size_t)mg_xch_n_send, "mg_xch_send_buf");
        if(d_send && MGd_xch_send_indices) {
            const int *sidx = MGd_xch_send_indices;
            Kokkos::parallel_for("mg_xch_pack_dev", Kokkos::RangePolicy<>(exec, 0, mg_xch_n_send),
                KOKKOS_LAMBDA(const int k) {d_send[k] = d_local[sidx[k]];});
            gizmo_gpu_copy_to_host(send.data(), d_send, (size_t)mg_xch_n_send * sizeof(double));
            mg_device_free_unfenced(d_send);
        } else {
            mg_device_free(d_send);
            MG_DeviceAllocFailed = 0;
            std::vector<double> local_h((size_t)DMAX(N_gas, 1));
            gizmo_gpu_copy_to_host(local_h.data(), d_local, (size_t)N_gas * sizeof(double));
            for(int k = 0; k < mg_xch_n_send; k++) {send[k] = local_h[mg_xch_send_indices[k]];}
        }
    }
    MPI_Alltoallv(send.data(), mg_xch_send_counts, mg_xch_send_offsets, MPI_DOUBLE,
                  MG_ExchangeValues.data(), mg_xch_recv_counts, mg_xch_recv_offsets, MPI_DOUBLE, MPI_COMM_WORLD);
    if(mg_xch_n_recv > 0 && d_remote) {
        gizmo_gpu_copy_to_device(d_remote, MG_ExchangeValues.data(), (size_t)mg_xch_n_recv * sizeof(double));
    }
}

static void mg_cleanup_exchange(void)
{
    Kokkos::fence("mg_cleanup_exchange");
    mg_device_free_unfenced(MGd_xch_send_indices);
    mg_device_free_unfenced(MGd_request_col);
    free(mg_xch_send_indices); mg_xch_send_indices = NULL;
    free(mg_xch_recv_offsets); free(mg_xch_send_offsets); free(mg_xch_recv_counts); free(mg_xch_send_counts);
    mg_xch_recv_offsets = mg_xch_send_offsets = mg_xch_recv_counts = mg_xch_send_counts = NULL;
    MG_ExchangeValues.clear(); MG_ExchangeValues.shrink_to_fit();
    MG_RequestCol.clear(); MG_RequestCol.shrink_to_fit();
    MG_RemoteSlot.clear(); MG_RemoteSlot.shrink_to_fit();
}


/* ==================================================================================== */
/* Assembly over a symmetric CSR whose rows cover every local gas cell                   */
/* ==================================================================================== */

/* the CSR the graph is built from: host arrays (read by the labelling) and their device copy */
struct mg_csr {
    const int *rows; const int64_t *offsets; const int *neighbors; int n_rows;   /* host */
    const int *d_rows; const int64_t *d_offsets; const int *d_neighbors;          /* device */
};

/* the kernel values compute_finitevol_faces reads for one face */
struct mg_face_kernel { Vec3<double> dp; double r, wk_i, wk_j, dwk_i, dwk_j, h_i; };

/* Builds the physical graph (MGd_*) and the per-row values on the device, copies the per-row
   values into MG_Rows, the kept flag of every CSR entry into `kept` (for the labelling, which walks
   the host CSR), and each row's cross-task faces into MG_Remote*. Returns 0 if device memory
   could not be had on some task (collective). */
/* The face-weight normalisation this solve's coefficients use (MHD_MODIFIED_GRADIENT_RELATIVE_FIELD_WEIGHT): 1 / mean |B|^2 over the
   cells of the solve (0 if the field is zero everywhere). It becomes All.MG_RelativeFieldInvMeanB2 only when the solve is accepted
   (mg_commit_solution), together with the coefficients it belongs to; a rejected solve leaves the previous pair in place. */
static double MG_CandidateInvMeanB2 = 0;

/* whether a cell is a row of the MG graph: the coefficients, the field normalisation and the commit all use this one test */
GIZMO_GPU_FUNCTION static inline bool mg_cell_in_graph(const struct particle_data &p, const struct gas_cell_data &c)
{
    return (p.Type == 0) && (p.Mass > 0) && (c.Density > 0) && (p.KernelRadius > 0);
}

/* Materializes MG_Rows[0..N_gas).{Rdiag, rhs, flux_scale} on host lazily when a host solver,
 * multi-piece rank, or host commit needs them. No-op if already populated. */
static void mg_ensure_host_row_scalars(void)
{
    if(MG_HostRowsPopulated) {return;}
    if(!MG_Rows) {MG_Rows = (struct mg_row_data *) calloc((size_t)DMAX(N_gas, 1), sizeof(struct mg_row_data));}
    if(N_gas > 0 && MGd_rdiag && MGd_rhs && MGd_s) {
        std::vector<double> host_rdiag((size_t)N_gas), host_rhs((size_t)N_gas), host_s((size_t)N_gas);
        gizmo_gpu_copy_to_host(host_rdiag.data(), MGd_rdiag, (size_t)N_gas * sizeof(double));
        gizmo_gpu_copy_to_host(host_rhs.data(), MGd_rhs, (size_t)N_gas * sizeof(double));
        gizmo_gpu_copy_to_host(host_s.data(), MGd_s, (size_t)N_gas * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)N_gas))
#endif
        for(int i = 0; i < N_gas; i++) {
            MG_Rows[i].Rdiag = host_rdiag[i];
            MG_Rows[i].rhs = host_rhs[i];
            MG_Rows[i].flux_scale = host_s[i];
        }
    }
    MG_HostRowsPopulated = 1;
}

static int mg_build_graph(const struct mg_csr *csr, long long n_cand)
{
    const int n_rows = csr->n_rows, n_gas = N_gas;
    const int num_local = ghost_get_num_local(), num_ghosts = (NTask > 1) ? ghost_get_num_ghosts() : 0;
    const long long first_local = MG_TaskRowOffsets[ThisTask], end_local = first_local + n_gas;
    MG_DeviceBytesRequested = 0;
    MG_HostRowsPopulated = 0;

    double *d_cand_q = mg_device_alloc<double>((size_t)n_cand, "mg_graph_candidate_q");
    unsigned char *d_cand_kept = mg_device_alloc<unsigned char>((size_t)n_cand, "mg_graph_candidate_kept");
    MGd_rdiag = mg_device_alloc<double>((size_t)n_gas, "mg_graph_rdiag");
    MGd_rhs = mg_device_alloc<double>((size_t)n_gas, "mg_graph_rhs");
    MGd_s = mg_device_alloc<double>((size_t)n_gas, "mg_graph_flux_scale");
    long long *d_count = mg_device_alloc<long long>((size_t)n_gas + 1, "mg_graph_row_count");
    long long *d_task_off = mg_device_alloc<long long>((size_t)NTask + 1, "mg_graph_task_offsets");
    int *d_home_rank = mg_device_alloc<int>((size_t)num_ghosts, "mg_graph_ghost_home_rank");
    int *d_home_index = mg_device_alloc<int>((size_t)num_ghosts, "mg_graph_ghost_home_index");
    MGd_off = mg_device_alloc<long long>((size_t)n_gas + 1, "mg_graph_offsets");
    int failed = MG_DeviceAllocFailed;
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(failed) {
        Kokkos::fence("mg_build_graph_fail0");
        mg_device_free_unfenced(d_cand_q); mg_device_free_unfenced(d_cand_kept);
        mg_device_free_unfenced(MGd_rdiag); mg_device_free_unfenced(MGd_rhs); mg_device_free_unfenced(MGd_s);
        mg_device_free_unfenced(d_count); mg_device_free_unfenced(d_task_off);
        mg_device_free_unfenced(d_home_rank); mg_device_free_unfenced(d_home_index); mg_device_free_unfenced(MGd_off);
        MG_DeviceAllocFailed = 0;
        return 0;
    }
    gizmo_gpu_copy_to_device(d_task_off, MG_TaskRowOffsets.data(), (size_t)(NTask + 1) * sizeof(long long));
    if(num_ghosts > 0) {
        gizmo_gpu_copy_to_device(d_home_rank, ghost_get_home_rank(), (size_t)num_ghosts * sizeof(int));
        gizmo_gpu_copy_to_device(d_home_index, ghost_get_home_index(), (size_t)num_ghosts * sizeof(int));
    }

    gpu_particles_arena_acquire(NumPart, P, CellP);
    struct particle_data *Pd = gpu_particles_arena_P();
    struct gas_cell_data *Cd = gpu_particles_arena_CellP();
    const int *rows = csr->d_rows; const int64_t *off = csr->d_offsets; const int *ngb = csr->d_neighbors;
    double *d_rdiag = MGd_rdiag, *d_rhs = MGd_rhs, *d_s = MGd_s;

    Kokkos::parallel_for("mg_row_zero", Kokkos::RangePolicy<>(0, n_gas + 1), KOKKOS_LAMBDA(const int i) {
        d_count[i] = 0;
        if(i < n_gas) {d_rdiag[i] = 0; d_rhs[i] = 0; d_s[i] = 0;}
    });

#ifdef MHD_MODIFIED_GRADIENT_RELATIVE_FIELD_WEIGHT
    {   /* this solve's mean |B|^2, over the same cells the coefficients below keep as rows */
        double sum_Bsq = 0, n_cells = 0;
        Kokkos::parallel_reduce("mg_field_mean_sum", Kokkos::RangePolicy<>(0, n_rows), KOKKOS_LAMBDA(const int aa, double &s) {
            const int i = rows[aa];
            if(mg_cell_in_graph(Pd[i], Cd[i])) {s += Cd[i].Bfield().norm_sq();}
        }, sum_Bsq);
        Kokkos::parallel_reduce("mg_field_mean_count", Kokkos::RangePolicy<>(0, n_rows), KOKKOS_LAMBDA(const int aa, double &c) {
            const int i = rows[aa];
            if(mg_cell_in_graph(Pd[i], Cd[i])) {c += 1;}
        }, n_cells);
        double totals[2] = {sum_Bsq, n_cells};
        MPI_Allreduce(MPI_IN_PLACE, totals, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MG_CandidateInvMeanB2 = (totals[0] > 0) ? totals[1] / totals[0] : 0.0;
    }
#endif
    const double inv_mean_Bsq = MG_CandidateInvMeanB2;

    /* Coefficients: one thread per row, faces in CSR order (each face appears in both of its rows'
       CSR; a row accumulates only itself, so rows are independent). Each face is evaluated in one
       orientation, with the cell of the smaller global row as "i", whichever of its two rows (on
       whichever task) is doing the work: whether the face is kept, its coefficient and its flux are then
       the same bits in both rows, and its right-hand-side term exactly opposite. Evaluated from each end,
       the two orientations round differently (fused multiply-adds), and a face whose area nearly cancels
       could be kept in one row and dropped in the other, leaving the matrix unsymmetric. */
    Kokkos::parallel_for("mg_coefficients", Kokkos::RangePolicy<>(0, n_rows), KOKKOS_LAMBDA(const int aa) {
        const int i = rows[aa];
        if(!mg_cell_in_graph(Pd[i], Cd[i])) {
            for(int64_t nn = off[aa]; nn < off[aa+1]; nn++) {d_cand_kept[nn] = 0;}
            return;
        }
        const long long row_i = first_local + i;
        double rdiag = 0, rhs = 0, flux_scale = 0;
        long long n_kept = 0;

        for(int64_t nn = off[aa]; nn < off[aa+1]; nn++) {
            d_cand_kept[nn] = 0;
            int j = ngb[nn];
            if(!mg_cell_in_graph(Pd[j], Cd[j])) continue;
            const long long row_j = (j < num_local) ? first_local + j : d_task_off[d_home_rank[j - num_local]] + d_home_index[j - num_local];
            const int a = (row_i < row_j) ? i : j, b = (row_i < row_j) ? j : i;   /* the face's orientation */
            const double sign = (a == i) ? 1.0 : -1.0;                             /* this row's side of it */

            struct mg_face_kernel kernel;
            kernel.dp = Pd[a].Pos - Pd[b].Pos;
            nearest_xyz(kernel.dp);
            double h_a = Pd[a].KernelRadius, h_b = Pd[b].KernelRadius, r2 = kernel.dp.norm_sq();
            if(r2 <= 0 || (r2 >= h_a * h_a && r2 >= h_b * h_b)) continue;
            kernel.r = sqrt(r2); kernel.h_i = h_a;
            double u, hinv, hinv3, hinv4;
            if(kernel.r < h_a) {kernel_hinv(h_a, &hinv, &hinv3, &hinv4); u = kernel.r * hinv; kernel_main(u, hinv3, hinv4, &kernel.wk_i, &kernel.dwk_i, 0);} else {kernel.wk_i = kernel.dwk_i = 0;}
            if(kernel.r < h_b) {kernel_hinv(h_b, &hinv, &hinv3, &hinv4); u = kernel.r * hinv; kernel_main(u, hinv3, hinv4, &kernel.wk_j, &kernel.dwk_j, 0);} else {kernel.wk_j = kernel.dwk_j = 0;}

            double V_a = Pd[a].Mass / Cd[a].Density, V_b = Pd[b].Mass / Cd[b].Density;
            double cnumcrit2 = ((double)CONDITION_NUMBER_DANGER)*((double)CONDITION_NUMBER_DANGER) - Cd[a].ConditionNumber*Cd[a].ConditionNumber;
            Vec3<double> Face_Area_Vec; double Face_Area_Norm, Vi_inv_corr_unused, Vj_inv_corr_unused;
            compute_finitevol_faces(Cd[a], Cd[b], kernel, 1.0 / (MIN_REAL_NUMBER + kernel.r), r2, V_a, V_b,
                                    pow(V_a, 1./NUMDIMS) * All.cf_atime, pow(V_b, 1./NUMDIMS) * All.cf_atime, cnumcrit2,
                                    Face_Area_Vec, Face_Area_Norm, Vi_inv_corr_unused, Vj_inv_corr_unused);
            if(Face_Area_Norm <= 0) continue;

            double Qnorm2 = mg_face_shift_factor(r2, Cd[a].Bfield().norm_sq(), Cd[b].Bfield().norm_sq(), inv_mean_Bsq) * Face_Area_Vec.norm_sq() + 1.0e-60;
            rdiag += Qnorm2;

            /* face states as hydro reconstructs them at the face midpoint (x_ab - x_a = -dp/2, x_ab - x_b = +dp/2),
               using the same pairwise-limited reconstruct_face_states() and limiter mode so the MG solve projects
               the exact bounded face states hydro feeds to the Riemann solver (preventing unbounded linear
               extrapolation across high resolution-contrast faces where 0.5*|dp| >> h_b). */
            Vec3<double> Ba = Cd[a].Bfield(), Bb = Cd[b].Bfield();
            NGB_SHEARBOX_BOUNDARY_BCORR_(Pd[a].Pos, Pd[b].Pos, Bb, -1);
            Vec3<double> Bface_a = Ba, Bface_b = Bb;
            const int slim_mode = mhd_B_face_limiter_mode(Cd[a].FlagForConstrainedGradients, Cd[b].FlagForConstrainedGradients, 0);
            double dist_a[3] = {-0.5 * kernel.dp[0], -0.5 * kernel.dp[1], -0.5 * kernel.dp[2]};
            double dist_b[3] = { 0.5 * kernel.dp[0],  0.5 * kernel.dp[1],  0.5 * kernel.dp[2]};
            for(int k = 0; k < 3; k++) {
                reconstruct_face_states(Ba[k], Cd[a].Gradients.B[k], Bb[k], Cd[b].Gradients.B[k],
                                        dist_a, dist_b, &Bface_b[k], &Bface_a[k], slim_mode);
            }
            rhs += sign * (0.5 * dot(Bface_a + Bface_b, Face_Area_Vec));
            flux_scale += 0.5 * (sqrt(Bface_a.norm_sq()) + sqrt(Bface_b.norm_sq())) * Face_Area_Norm;

            d_cand_q[nn] = Qnorm2; d_cand_kept[nn] = 1; n_kept++;
        }
        d_rdiag[i] = rdiag; d_rhs[i] = rhs; d_s[i] = flux_scale; d_count[i] = n_kept;
    });

    /* each row's place in the physical graph */
    long long n_edges = 0;
    long long *graph_off = MGd_off;   /* lambdas capture locals, never file-scope variables */
    Kokkos::parallel_scan("mg_graph_offsets", Kokkos::RangePolicy<>(0, n_gas + 1), KOKKOS_LAMBDA(const int i, long long &partial, const bool final) {
        long long c = (i < n_gas) ? d_count[i] : 0;
        if(final) {graph_off[i] = partial;}
        partial += c;
    }, n_edges);
    MGd_col = mg_device_alloc<long long>((size_t)n_edges, "mg_graph_columns");
    MGd_q = mg_device_alloc<double>((size_t)n_edges, "mg_graph_coefficients");
    failed = MG_DeviceAllocFailed;
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    if(!failed) {
        long long *gcol = MGd_col, *goff = MGd_off; double *gq = MGd_q;
        /* compact each row's kept faces with their global columns (owner known per face: this task, or the
           ghost's home), then sort the row into its summation order */
        Kokkos::parallel_for("mg_graph_compact", Kokkos::RangePolicy<>(0, n_rows), KOKKOS_LAMBDA(const int aa) {
            const int i = rows[aa];
            long long base = goff[i], k = base;
            for(int64_t nn = off[aa]; nn < off[aa+1]; nn++) {
                if(!d_cand_kept[nn]) continue;
                int j = ngb[nn];
                gcol[k] = (j < num_local) ? first_local + j : d_task_off[d_home_rank[j - num_local]] + d_home_index[j - num_local];
                gq[k] = d_cand_q[nn];
                k++;
            }
            mg_sort_row(gcol + base, gq + base, k - base, first_local, end_local);
        });
        /* every row's cross-task faces: count, place, copy (in the row's order) */
        Kokkos::parallel_for("mg_graph_remote_count", Kokkos::RangePolicy<>(0, n_gas), KOKKOS_LAMBDA(const int i) {
            d_count[i] = goff[i+1] - mg_local_end(gcol, goff[i], goff[i+1], first_local, end_local);
        });
    }
    /* Fence once after mg_graph_compact / mg_graph_remote_count so candidate buffers can be freed
       unfenced before remote extraction allocates its scratch buffers. */
    Kokkos::fence("mg_build_graph_cand_done");
    mg_device_free_unfenced(d_cand_q); mg_device_free_unfenced(d_cand_kept);
    mg_device_free_unfenced(d_task_off); mg_device_free_unfenced(d_home_rank); mg_device_free_unfenced(d_home_index);

    if(!failed) {
        std::vector<long long> host_count((size_t)DMAX(n_gas, 1), 0);
        gizmo_gpu_copy_to_host(host_count.data(), d_count, (size_t)n_gas * sizeof(long long));
        MG_RemoteOff.assign((size_t)n_gas + 1, 0);
        for(int i = 0; i < n_gas; i++) {MG_RemoteOff[i+1] = MG_RemoteOff[i] + host_count[i];}
        const long long n_remote = MG_RemoteOff[n_gas];
        long long *d_roff = mg_device_alloc<long long>((size_t)n_gas + 1, "mg_graph_remote_offsets");
        long long *d_rcol = mg_device_alloc<long long>((size_t)n_remote, "mg_graph_remote_columns");
        double *d_rq = mg_device_alloc<double>((size_t)n_remote, "mg_graph_remote_coefficients");
        failed = MG_DeviceAllocFailed;
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(!failed) {
            gizmo_gpu_copy_to_device(d_roff, MG_RemoteOff.data(), (size_t)(n_gas + 1) * sizeof(long long));
            long long *gcol = MGd_col, *goff = MGd_off; double *gq = MGd_q;
            Kokkos::parallel_for("mg_graph_remote_copy", Kokkos::RangePolicy<>(0, n_gas), KOKKOS_LAMBDA(const int i) {
                long long k = d_roff[i];
                for(long long e = mg_local_end(gcol, goff[i], goff[i+1], first_local, end_local); e < goff[i+1]; e++) {d_rcol[k] = gcol[e]; d_rq[k] = gq[e]; k++;}
            });
            MG_RemoteCol.resize((size_t)DMAX(n_remote, 1LL)); MG_RemoteQ.resize((size_t)DMAX(n_remote, 1LL));
            if(n_remote > 0) {
                gizmo_gpu_copy_to_host(MG_RemoteCol.data(), d_rcol, (size_t)n_remote * sizeof(long long));
                gizmo_gpu_copy_to_host(MG_RemoteQ.data(), d_rq, (size_t)n_remote * sizeof(double));
            } else {
                Kokkos::fence("mg_graph_remote_empty");
            }
            MG_RemoteCol.resize((size_t)n_remote); MG_RemoteQ.resize((size_t)n_remote);
        } else {
            Kokkos::fence("mg_graph_remote_fail");
        }
        mg_device_free_unfenced(d_roff); mg_device_free_unfenced(d_rcol); mg_device_free_unfenced(d_rq);
    }
    mg_device_free_unfenced(d_count);
    MG_DeviceAllocFailed = 0;
    if(failed) {
        Kokkos::fence("mg_build_graph_fail1");
        mg_device_free_unfenced(MGd_col); mg_device_free_unfenced(MGd_q); mg_device_free_unfenced(MGd_off);
        mg_device_free_unfenced(MGd_rdiag); mg_device_free_unfenced(MGd_rhs); mg_device_free_unfenced(MGd_s);
        return 0;
    }

#if defined(MHD_MODIFIED_GRADIENT_CG_ONLY) || defined(MHD_MODIFIED_GRADIENT_USE_PARDISO)
    MG_HostOff.resize((size_t)n_gas + 1); MG_HostCol.resize((size_t)DMAX(n_edges, 1LL)); MG_HostQ.resize((size_t)DMAX(n_edges, 1LL));
    gizmo_gpu_copy_to_host(MG_HostOff.data(), MGd_off, (size_t)(n_gas + 1) * sizeof(long long));
    gizmo_gpu_copy_to_host(MG_HostCol.data(), MGd_col, (size_t)n_edges * sizeof(long long));
    gizmo_gpu_copy_to_host(MG_HostQ.data(), MGd_q, (size_t)n_edges * sizeof(double));
#endif
    return 1;
}

static void mg_free_graph(void)
{
    Kokkos::fence("mg_free_graph");
    mg_device_free_unfenced(MGd_off); mg_device_free_unfenced(MGd_col); mg_device_free_unfenced(MGd_q);
    mg_device_free_unfenced(MGd_rdiag); mg_device_free_unfenced(MGd_rhs); mg_device_free_unfenced(MGd_s);
    mg_device_free_unfenced(MGd_solved); mg_device_free_unfenced(MGd_in_solved_piece);
    mg_device_free_unfenced(MGd_diag); mg_device_free_unfenced(MGd_anchor); mg_device_free_unfenced(MGd_piece);
#if defined(MG_HYPRE_ON_DEVICE)
    mg_device_free_unfenced(MGd_rhs_solved);
#endif
    MG_HostRowsPopulated = 0;
    MG_FastSinglePiece = 0;
    MG_SinglePieceLabel = -1;
    MG_SinglePieceAnchor = -1;
    MG_LocalPieceLabels.clear(); MG_LocalPieceLabels.shrink_to_fit();
    MG_RowPieceSlot.clear(); MG_RowPieceSlot.shrink_to_fit();
    MG_LocalRoot.clear(); MG_LocalRoot.shrink_to_fit();
    MG_HasEdge.clear(); MG_HasEdge.shrink_to_fit();
    MG_RootToPiece.clear(); MG_RootToPiece.shrink_to_fit();
    MG_RemoteOff.clear(); MG_RemoteCol.clear(); MG_RemoteQ.clear();
    MG_RemoteOff.shrink_to_fit(); MG_RemoteCol.shrink_to_fit(); MG_RemoteQ.shrink_to_fit();
#if defined(MHD_MODIFIED_GRADIENT_CG_ONLY) || defined(MHD_MODIFIED_GRADIENT_USE_PARDISO)
    MG_HostOff.clear(); MG_HostCol.clear(); MG_HostQ.clear();
    MG_HostOff.shrink_to_fit(); MG_HostCol.shrink_to_fit(); MG_HostQ.shrink_to_fit();
#endif
}


/* ==================================================================================== */
/* Symmetry: every face (i -> j, q) has its reverse (j -> i, q).                          */
/* ==================================================================================== */

static long long mg_count_asymmetric_entries(void)
{
    const int n_gas = N_gas;
    const long long first_local = MG_TaskRowOffsets[ThisTask], end_local = first_local + n_gas;
    const long long *gcol = MGd_col, *goff = MGd_off; const double *gq = MGd_q;
    /* faces to cells on this task: binary search of the reverse in the neighbour's sorted row */
    long long bad = 0;
    Kokkos::parallel_reduce("mg_symmetry_local", Kokkos::RangePolicy<>(0, n_gas), KOKKOS_LAMBDA(const int i, long long &nbad) {
        long long lend = mg_local_end(gcol, goff[i], goff[i+1], first_local, end_local);
        for(long long e = goff[i]; e < lend; e++) {
            long long j = gcol[e] - first_local, me = first_local + i;
            long long jend = mg_local_end(gcol, goff[j], goff[j+1], first_local, end_local);
            long long r = mg_lower_bound(gcol, goff[j], jend, me);
            double a = gq[e], b = (r < jend && gcol[r] == me) ? gq[r] : 0;
            if(r >= jend || gcol[r] != me || !(fabs(a - b) <= MG_SYMMETRY_TOL * DMAX(fabs(a), fabs(b)))) {nbad++;}
        }
    }, bad);
    /* cross-task faces: send (my row, its row, q) to the owner, which looks for the reverse */
    auto close = [](double a, double b) {return fabs(a - b) <= MG_SYMMETRY_TOL * DMAX(fabs(a), fabs(b));};
    std::vector<int> scount(NTask, 0), rcount(NTask, 0), soff(NTask, 0), roff(NTask, 0), fill(NTask, 0);
    for(size_t k = 0; k < MG_RemoteCol.size(); k++) {scount[mg_row_owner(MG_RemoteCol[k])] += 3;}
    MPI_Alltoall(scount.data(), 1, MPI_INT, rcount.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int ns = 0, nr = 0; for(int t = 0; t < NTask; t++) {soff[t] = ns; roff[t] = nr; ns += scount[t]; nr += rcount[t];}
    std::vector<double> sbuf((size_t)DMAX(ns, 1)), rbuf((size_t)DMAX(nr, 1));
    for(int i = 0; i < n_gas; i++) for(long long e = MG_RemoteOff[i]; e < MG_RemoteOff[i+1]; e++) {
        int t = mg_row_owner(MG_RemoteCol[e]);
        size_t k = (size_t)(soff[t] + fill[t]); fill[t] += 3;
        sbuf[k] = i; sbuf[k+1] = (double)(MG_RemoteCol[e] - MG_TaskRowOffsets[t]); sbuf[k+2] = MG_RemoteQ[e];
    }
    MPI_Alltoallv(sbuf.data(), scount.data(), soff.data(), MPI_DOUBLE, rbuf.data(), rcount.data(), roff.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    const size_t n_rec_triples = (size_t)nr / 3;
    std::vector<int> rec_task;
    if(n_rec_triples >= 2048) {
        rec_task.resize(n_rec_triples);
        for(int t = 0; t < NTask; t++) {
            const size_t b0 = (size_t)roff[t] / 3, b1 = (size_t)(roff[t] + rcount[t]) / 3;
            for(size_t idx = b0; idx < b1; idx++) {rec_task[idx] = t;}
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:bad)
#endif
        for(size_t idx = 0; idx < n_rec_triples; idx++) {
            const size_t k = idx * 3;
            const int t = rec_task[idx];
            long long sender = mg_global_row(t, (int) rbuf[k]);
            int j = (int) rbuf[k+1];
            if(j < 0 || j >= n_gas) {bad++; continue;}
            const long long *first = MG_RemoteCol.data() + MG_RemoteOff[j], *last = MG_RemoteCol.data() + MG_RemoteOff[j+1];
            const long long *e = std::lower_bound(first, last, sender);
            if(e == last || *e != sender || !close(MG_RemoteQ[e - MG_RemoteCol.data()], rbuf[k+2])) {bad++;}
        }
    } else {
        for(int t = 0; t < NTask; t++) for(int k = roff[t]; k < roff[t] + rcount[t]; k += 3) {
            long long sender = mg_global_row(t, (int) rbuf[k]);
            int j = (int) rbuf[k+1];
            if(j < 0 || j >= n_gas) {bad++; continue;}
            const long long *first = MG_RemoteCol.data() + MG_RemoteOff[j], *last = MG_RemoteCol.data() + MG_RemoteOff[j+1];
            const long long *e = std::lower_bound(first, last, sender);
            if(e == last || *e != sender || !close(MG_RemoteQ[e - MG_RemoteCol.data()], rbuf[k+2])) {bad++;}
        }
    }
    long long bad_global = 0;
    MPI_Allreduce(&bad, &bad_global, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    return bad_global;
}


/* ==================================================================================== */
/* Connected pieces of the graph                                                          */
/* ==================================================================================== */

static int mg_find(std::vector<int> &parent, int a) {while(parent[a] != a) {parent[a] = parent[parent[a]]; a = parent[a];} return a;}

struct mg_piece_graph_report {long long pieces, cross_task_links; int rounds; int replicated; int cc_rounds; int ok;};

/* Label each row with its connected piece (smallest global row id in the piece).
 * Local connected components run in parallel on the Kokkos default execution space directly
 * over the compact device physical graph (MGd_off/MGd_col) via race-free two-array
 * Shiloach-Vishkin hook + full compress (identical path across HIP, CUDA, and CPU OpenMP;
 * zero host CSR or kept[] copy). Cross-task links are resolved via the existing gather or
 * propagation protocol, and non-trivial pieces (rows with >=1 face) are indexed densely
 * without per-row hash lookups. Edge-less rows (MGd_off[i+1]==MGd_off[i]) own themselves. */
static struct mg_piece_graph_report mg_label_pieces(void)
{
    struct mg_piece_graph_report rep = {0, 0, 0, 1, 0, 1};
    const int n_gas = N_gas;
    const long long first_local = MG_TaskRowOffsets[ThisTask], end_local = first_local + n_gas;
    MG_DeviceBytesRequested = 0;

    int *d_ro = mg_device_alloc<int>((size_t)n_gas, "mg_cc_parent_ro");
    int *d_wr = mg_device_alloc<int>((size_t)n_gas, "mg_cc_parent_wr");
    unsigned char *d_has_edge = mg_device_alloc<unsigned char>((size_t)n_gas, "mg_cc_has_edge");
    int failed = MG_DeviceAllocFailed;
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MG_DeviceAllocFailed = 0;
    if(failed) {
        Kokkos::fence("mg_cc_alloc_fail");
        mg_device_free_unfenced(d_ro); mg_device_free_unfenced(d_wr); mg_device_free_unfenced(d_has_edge);
        rep.ok = 0;
        return rep;
    }

    const Kokkos::DefaultExecutionSpace exec;
    const long long *gcol = MGd_col, *goff = MGd_off;
    Kokkos::parallel_for("mg_cc_init", Kokkos::RangePolicy<>(exec, 0, n_gas), KOKKOS_LAMBDA(const int i) {
        d_ro[i] = i;
        d_wr[i] = i;
        d_has_edge[i] = (goff[i + 1] > goff[i]) ? (unsigned char)1 : (unsigned char)0;
    });

    using UmDevI = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using UmDevCI = Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    for(int iter = 0; n_gas > 0 && iter <= n_gas; ++iter) {
        int changed = 0;
        Kokkos::parallel_reduce("mg_cc_hook", Kokkos::RangePolicy<>(exec, 0, n_gas),
            KOKKOS_LAMBDA(const int i, int &l_changed) {
                const long long lend = mg_local_end(gcol, goff[i], goff[i + 1], first_local, end_local);
                const int pi = d_ro[i];
                for(long long e = goff[i]; e < lend; e++) {
                    const int j = (int)(gcol[e] - first_local);
                    const int pj = d_ro[j];
                    if(pi != pj) {
                        const int hi = (pi > pj) ? pi : pj;
                        const int lo = (pi > pj) ? pj : pi;
                        if(Kokkos::atomic_fetch_min(&d_wr[hi], lo) > lo) {l_changed |= 1;}
                    }
                }
            }, Kokkos::BOr<int>(changed));
        rep.cc_rounds++;
        if(!changed) {break;}
        Kokkos::parallel_for("mg_cc_compress", Kokkos::RangePolicy<>(exec, 0, n_gas), KOKKOS_LAMBDA(const int i) {
            int r = d_wr[i];
            while(d_wr[r] != r) {r = d_wr[r];}
            d_ro[i] = r;
        });
        Kokkos::deep_copy(exec, UmDevI(d_wr, (size_t)n_gas), UmDevCI(d_ro, (size_t)n_gas));
    }

    MG_LocalRoot.resize((size_t)DMAX(n_gas, 1));
    MG_HasEdge.resize((size_t)DMAX(n_gas, 1));
    if(n_gas > 0) {
        gizmo_gpu_copy_to_host(MG_LocalRoot.data(), d_ro, (size_t)n_gas * sizeof(int));
        gizmo_gpu_copy_to_host(MG_HasEdge.data(), d_has_edge, (size_t)n_gas * sizeof(unsigned char));
    } else {
        Kokkos::fence("mg_cc_empty");
    }
    mg_device_free_unfenced(d_ro); mg_device_free_unfenced(d_wr); mg_device_free_unfenced(d_has_edge);

    /* Exchange only boundary rows' local piece labels (no full N_gas double array needed). */
    {
        std::vector<double> send((size_t)DMAX(mg_xch_n_send, 1));
        for(int k = 0; k < mg_xch_n_send; k++) {
            send[k] = (double)(first_local + (long long)MG_LocalRoot[mg_xch_send_indices[k]]);
        }
        MPI_Alltoallv(send.data(), mg_xch_send_counts, mg_xch_send_offsets, MPI_DOUBLE,
                      MG_ExchangeValues.data(), mg_xch_recv_counts, mg_xch_recv_offsets, MPI_DOUBLE, MPI_COMM_WORLD);
    }

    struct link {long long mine, theirs; int task;};
    std::vector<link> links;
    links.reserve(MG_RemoteCol.size());
    for(int i = 0; i < n_gas; i++) {
        if(MG_RemoteOff[i] == MG_RemoteOff[i + 1]) {continue;}
        const long long my_lbl = first_local + (long long)MG_LocalRoot[i];
        for(long long e = MG_RemoteOff[i]; e < MG_RemoteOff[i + 1]; e++) {
            long long c = MG_RemoteCol[e];
            links.push_back({my_lbl, (long long)MG_ExchangeValues[MG_RemoteSlot[e]], mg_row_owner(c)});
        }
    }
    std::sort(links.begin(), links.end(), [](const link &a, const link &b) {
        return (a.mine != b.mine) ? (a.mine < b.mine) : ((a.theirs != b.theirs) ? (a.theirs < b.theirs) : (a.task < b.task));
    });
    links.erase(std::unique(links.begin(), links.end(), [](const link &a, const link &b) {
        return a.mine == b.mine && a.theirs == b.theirs;
    }), links.end());
    long long n_links = (long long)links.size();
    MPI_Allreduce(&n_links, &rep.cross_task_links, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    std::unordered_map<long long, long long> resolved;
    for(const link &l : links) {resolved[l.mine] = l.mine;}
    if(rep.cross_task_links > 0) {
        const long long replicated_bytes = 2LL * rep.cross_task_links * (long long)sizeof(long long);
        rep.replicated = (replicated_bytes <= MG_REPLICATED_PIECE_GRAPH_MAX_BYTES) && (2LL * rep.cross_task_links < (long long)INT_MAX);
        if(rep.replicated) {
            int my_count = 2 * (int)links.size();
            std::vector<int> counts(NTask), displs(NTask);
            MPI_Allgather(&my_count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
            int total = 0; for(int t = 0; t < NTask; t++) {displs[t] = total; total += counts[t];}
            std::vector<long long> mine_flat((size_t)DMAX(my_count, 1)), all_flat((size_t)DMAX(total, 1));
            for(size_t k = 0; k < links.size(); k++) {mine_flat[2 * k] = links[k].mine; mine_flat[2 * k + 1] = links[k].theirs;}
            MPI_Allgatherv(mine_flat.data(), my_count, MPI_LONG_LONG, all_flat.data(), counts.data(), displs.data(), MPI_LONG_LONG, MPI_COMM_WORLD);
            std::vector<long long> labels(all_flat.begin(), all_flat.begin() + total);
            std::sort(labels.begin(), labels.end()); labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
            std::vector<int> lparent(labels.size());
            for(size_t k = 0; k < labels.size(); k++) {lparent[k] = (int)k;}
            auto index_of = [&labels](long long v) {return (int)(std::lower_bound(labels.begin(), labels.end(), v) - labels.begin());};
            for(int k = 0; k < total; k += 2) {
                int a = mg_find(lparent, index_of(all_flat[k])), b = mg_find(lparent, index_of(all_flat[k + 1]));
                if(a != b) {if(a < b) {lparent[b] = a;} else {lparent[a] = b;}}
            }
            for(auto &kv : resolved) {kv.second = labels[mg_find(lparent, index_of(kv.first))];}
        } else {
            std::vector<int> scount(NTask), rcount(NTask), soff(NTask), roff(NTask), fill(NTask);
            for(int changed_global = 1; changed_global; ) {
                rep.rounds++;
                std::fill(scount.begin(), scount.end(), 0); std::fill(fill.begin(), fill.end(), 0);
                for(const link &l : links) {scount[l.task] += 2;}
                MPI_Alltoall(scount.data(), 1, MPI_INT, rcount.data(), 1, MPI_INT, MPI_COMM_WORLD);
                int ns = 0, nr = 0; for(int t = 0; t < NTask; t++) {soff[t] = ns; roff[t] = nr; ns += scount[t]; nr += rcount[t];}
                std::vector<long long> sbuf((size_t)DMAX(ns, 1)), rbuf((size_t)DMAX(nr, 1));
                for(const link &l : links) {size_t k = (size_t)(soff[l.task] + fill[l.task]); fill[l.task] += 2; sbuf[k] = l.theirs; sbuf[k + 1] = resolved[l.mine];}
                MPI_Alltoallv(sbuf.data(), scount.data(), soff.data(), MPI_LONG_LONG, rbuf.data(), rcount.data(), roff.data(), MPI_LONG_LONG, MPI_COMM_WORLD);
                int changed = 0;
                for(int k = 0; k < nr; k += 2) {
                    auto it = resolved.find(rbuf[k]);
                    if(it == resolved.end()) {resolved[rbuf[k]] = rbuf[k + 1]; changed = 1;}
                    else if(rbuf[k + 1] < it->second) {it->second = rbuf[k + 1]; changed = 1;}
                }
                MPI_Allreduce(&changed, &changed_global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            }
        }
    }

    /* Map local roots -> global pieces densely in O(N_gas) with zero per-row hash lookups.
     * Edge-less rows (!MG_HasEdge[i]) form trivial 1-row pieces (piece = first_local + i)
     * and never enter MG_LocalPieceLabels or cross-task piece exchanges. */
    MG_RootToPiece.assign((size_t)DMAX(n_gas, 1), -1LL);
    for(const auto &kv : resolved) {
        const long long loc = kv.first - first_local;
        if(loc >= 0 && loc < n_gas) {MG_RootToPiece[(size_t)loc] = kv.second;}
    }

    MG_LocalPieceLabels.clear();
    long long pieces = 0;
    for(int i = 0; i < n_gas; i++) {
        if(!MG_HasEdge[i]) {
            pieces++;
            continue;
        }
        if(MG_LocalRoot[i] == i) {
            const long long p = (MG_RootToPiece[i] >= 0) ? MG_RootToPiece[i] : (first_local + i);
            MG_RootToPiece[i] = p;
            MG_LocalPieceLabels.push_back(p);
            if(p == first_local + i) {pieces++;}
        }
    }
    std::sort(MG_LocalPieceLabels.begin(), MG_LocalPieceLabels.end());
    MG_LocalPieceLabels.erase(std::unique(MG_LocalPieceLabels.begin(), MG_LocalPieceLabels.end()), MG_LocalPieceLabels.end());
    MPI_Allreduce(&pieces, &rep.pieces, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    MG_FastSinglePiece = (MG_LocalPieceLabels.size() <= 1) ? 1 : 0;
    MG_SinglePieceLabel = (MG_LocalPieceLabels.size() == 1) ? MG_LocalPieceLabels[0] : -1LL;
    MG_RowPieceSlot.clear();
    if(!MG_FastSinglePiece && n_gas > 0) {
        std::vector<int> root_to_slot((size_t)n_gas, -1);
        for(int i = 0; i < n_gas; i++) {
            if(MG_HasEdge[i] && MG_LocalRoot[i] == i) {
                const long long p = MG_RootToPiece[i];
                root_to_slot[i] = (int)(std::lower_bound(MG_LocalPieceLabels.begin(), MG_LocalPieceLabels.end(), p) - MG_LocalPieceLabels.begin());
            }
        }
        MG_RowPieceSlot.assign((size_t)n_gas, -1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n_gas))
#endif
        for(int i = 0; i < n_gas; i++) {
            if(MG_HasEdge[i]) {MG_RowPieceSlot[i] = root_to_slot[MG_LocalRoot[i]];}
        }
    }
    return rep;
}

static void mg_populate_host_pieces(void)
{
    if(!MG_Rows) {MG_Rows = (struct mg_row_data *) calloc((size_t)DMAX(N_gas, 1), sizeof(struct mg_row_data));}
    const long long first_local = MG_TaskRowOffsets[ThisTask];
    const int n_gas = N_gas;
    const int fast = MG_FastSinglePiece;
    const long long sp = MG_SinglePieceLabel;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n_gas))
#endif
    for(int i = 0; i < n_gas; i++) {
        if(!MG_HasEdge[i]) {MG_Rows[i].piece = first_local + i;}
        else if(fast) {MG_Rows[i].piece = sp;}
        else {MG_Rows[i].piece = MG_LocalPieceLabels[MG_RowPieceSlot[i]];}
    }
}

enum mg_piece_op {MG_PIECE_SUM, MG_PIECE_MAX, MG_PIECE_MIN};
static inline double mg_piece_identity(int op) {return (op == MG_PIECE_MAX) ? -HUGE_VAL : ((op == MG_PIECE_MIN) ? HUGE_VAL : 0.0);}
static inline void mg_piece_combine(int op, double *acc, double v) {if(op == MG_PIECE_MAX) {*acc = DMAX(*acc, v);} else if(op == MG_PIECE_MIN) {*acc = DMIN(*acc, v);} else {*acc += v;}}

/* Collective MPI reduction over non-trivial pieces: each rank supplies its own sorted
 * slot_label[0..M) and local partial values sum[0..M*nv). Ranks with M==0, M==1 (fast GPU path)
 * and M>1 (dense host path) interoperate seamlessly on this identical wire protocol. */
static void mg_exchange_piece_table(int nv, const std::vector<long long> &slot_label,
                                    std::vector<double> &sum, int op)
{
    const size_t n_local = slot_label.size();
    std::unordered_map<long long, int> extra_slot;
    std::vector<double> extra_sum;
    auto find_local = [&](long long lbl) -> int {
        auto it = std::lower_bound(slot_label.begin(), slot_label.end(), lbl);
        if(it != slot_label.end() && *it == lbl) {return (int)(it - slot_label.begin());}
        return -1;
    };

    const int rec = nv + 1;
    std::vector<int> scount(NTask, 0), rcount(NTask, 0), soff(NTask, 0), roff(NTask, 0), fill(NTask, 0);
    for(size_t s = 0; s < n_local; s++) {int o = mg_row_owner(slot_label[s]); if(o != ThisTask) {scount[o] += rec;}}
    MPI_Alltoall(scount.data(), 1, MPI_INT, rcount.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int ns = 0, nr = 0; for(int t = 0; t < NTask; t++) {soff[t] = ns; roff[t] = nr; ns += scount[t]; nr += rcount[t];}
    std::vector<double> sbuf((size_t)DMAX(ns, 1)), rbuf((size_t)DMAX(nr, 1));
    for(size_t s = 0; s < n_local; s++) {
        int o = mg_row_owner(slot_label[s]); if(o == ThisTask) continue;
        size_t k = (size_t)(soff[o] + fill[o]); fill[o] += rec;
        sbuf[k] = (double)slot_label[s]; for(int v = 0; v < nv; v++) {sbuf[k + 1 + v] = sum[s * nv + v];}
    }
    MPI_Alltoallv(sbuf.data(), scount.data(), soff.data(), MPI_DOUBLE, rbuf.data(), rcount.data(), roff.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    for(int k = 0; k < nr; k += rec) {
        long long l = (long long)rbuf[k];
        int ls = find_local(l);
        if(ls >= 0) {
            for(int v = 0; v < nv; v++) {mg_piece_combine(op, &sum[(size_t)ls * nv + v], rbuf[k + 1 + v]);}
        } else {
            auto it = extra_slot.find(l);
            int es;
            if(it == extra_slot.end()) {
                es = (int)(extra_sum.size() / (size_t)nv);
                extra_slot[l] = es;
                extra_sum.resize(extra_sum.size() + (size_t)nv, mg_piece_identity(op));
            } else {es = it->second;}
            for(int v = 0; v < nv; v++) {mg_piece_combine(op, &extra_sum[(size_t)es * nv + v], rbuf[k + 1 + v]);}
        }
    }
    for(int k = 0; k < nr; k += rec) {
        long long l = (long long)rbuf[k];
        int ls = find_local(l);
        const double *src = (ls >= 0) ? &sum[(size_t)ls * nv] : &extra_sum[(size_t)extra_slot[l] * nv];
        for(int v = 0; v < nv; v++) {rbuf[k + 1 + v] = src[v];}
    }
    MPI_Alltoallv(rbuf.data(), rcount.data(), roff.data(), MPI_DOUBLE, sbuf.data(), scount.data(), soff.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    for(int k = 0; k < ns; k += rec) {
        int ls = find_local((long long)sbuf[k]);
        if(ls >= 0) {for(int v = 0; v < nv; v++) {sum[(size_t)ls * nv + v] = sbuf[k + 1 + v];}}
    }
}

/* Dense-slot piece reduction for multi-piece ranks (M > 1): zero per-row hash lookups, exact Kahan sum.
 * Returns per-slot reduced values in piece_totals[0..M*nv). */
static void mg_piece_reduce_multi_host(int nv, const double *row_values, std::vector<double> &piece_totals, int op)
{
    const size_t M = MG_LocalPieceLabels.size();
    piece_totals.assign(M * (size_t)nv, mg_piece_identity(op));
    std::vector<double> comp(M * (size_t)nv, 0.0);
    for(int i = 0; i < N_gas; i++) {
        const int s = MG_RowPieceSlot[i];
        if(s < 0) {continue;}
        for(int v = 0; v < nv; v++) {
            double x = row_values[(size_t)i * nv + v];
            if(op == MG_PIECE_SUM) {
                double y = x - comp[(size_t)s * nv + v], t = piece_totals[(size_t)s * nv + v] + y;
                comp[(size_t)s * nv + v] = (t - piece_totals[(size_t)s * nv + v]) - y;
                piece_totals[(size_t)s * nv + v] = t;
            } else {mg_piece_combine(op, &piece_totals[(size_t)s * nv + v], x);}
        }
    }
    mg_exchange_piece_table(nv, MG_LocalPieceLabels, piece_totals, op);
}

/* Select each non-trivial piece's anchor (largest Rdiag, smallest global row on tie).
 * Fast single-piece ranks reduce directly on device from MGd_rdiag; multi-piece ranks use dense slots. */
static void mg_select_anchors(std::vector<long long> &multi_piece_anchors)
{
    const int n_gas = N_gas;
    const long long first_local = MG_TaskRowOffsets[ThisTask];
    const size_t M = MG_LocalPieceLabels.size();
    multi_piece_anchors.clear();

    if(MG_FastSinglePiece) {
        std::vector<double> pmax(M, mg_piece_identity(MG_PIECE_MAX));
        if(M == 1 && n_gas > 0) {
            const long long *goff = MGd_off;
            const double *d_rdiag = MGd_rdiag;
            double best = -HUGE_VAL;
            Kokkos::parallel_reduce("mg_anchor_max_rdiag", Kokkos::RangePolicy<>(0, n_gas),
                KOKKOS_LAMBDA(const int i, double &mx) {
                    if(goff[i + 1] == goff[i]) {return;}
                    const double r = d_rdiag[i];
                    const double v = (r > 1.0e-60 && isfinite(r)) ? r : 0.0;
                    if(v > mx) {mx = v;}
                }, Kokkos::Max<double>(best));
            pmax[0] = best;
        }
        mg_exchange_piece_table(1, MG_LocalPieceLabels, pmax, MG_PIECE_MAX);

        std::vector<double> pmin(M, mg_piece_identity(MG_PIECE_MIN));
        if(M == 1 && n_gas > 0) {
            const long long *goff = MGd_off;
            const double *d_rdiag = MGd_rdiag;
            const double best_rdiag = pmax[0];
            double best_row = HUGE_VAL;
            Kokkos::parallel_reduce("mg_anchor_min_row", Kokkos::RangePolicy<>(0, n_gas),
                KOKKOS_LAMBDA(const int i, double &mn) {
                    if(goff[i + 1] == goff[i]) {return;}
                    const double r = d_rdiag[i];
                    const double v = (r > 1.0e-60 && isfinite(r)) ? r : 0.0;
                    if(v == best_rdiag) {
                        const double gr = (double)(first_local + i);
                        if(gr < mn) {mn = gr;}
                    }
                }, Kokkos::Min<double>(best_row));
            pmin[0] = best_row;
        }
        mg_exchange_piece_table(1, MG_LocalPieceLabels, pmin, MG_PIECE_MIN);
        MG_SinglePieceAnchor = (M == 1) ? (long long)pmin[0] : -1LL;
        return;
    }

    mg_ensure_host_row_scalars();
    std::vector<double> v((size_t)DMAX(n_gas, 1), 0.0);
    for(int i = 0; i < n_gas; i++) {
        v[i] = (MG_HasEdge[i] && MG_Rows[i].Rdiag > 1.0e-60 && isfinite(MG_Rows[i].Rdiag)) ? MG_Rows[i].Rdiag : 0.0;
    }
    std::vector<double> pmax;
    mg_piece_reduce_multi_host(1, v.data(), pmax, MG_PIECE_MAX);
    for(int i = 0; i < n_gas; i++) {
        const int s = MG_RowPieceSlot[i];
        v[i] = (s >= 0 && v[i] == pmax[s]) ? (double)(first_local + i) : HUGE_VAL;
    }
    std::vector<double> pmin;
    mg_piece_reduce_multi_host(1, v.data(), pmin, MG_PIECE_MIN);
    multi_piece_anchors.resize(M);
    for(size_t s = 0; s < M; s++) {multi_piece_anchors[s] = (long long)pmin[s];}
    mg_populate_host_pieces();
    for(int i = 0; i < n_gas; i++) {
        const int s = MG_RowPieceSlot[i];
        MG_Rows[i].anchor = (s >= 0) ? multi_piece_anchors[s] : (first_local + i);
    }
}


/* ==================================================================================== */
/* The true (unpinned) operator on a solution: residual terms of every row               */
/* ==================================================================================== */

struct mg_solve_metrics {double G, P, M, P0, M0, C; int any_rows; long long n_unexplained;};

/* Fused device-resident residual evaluation and solution judgement: computes v, e_bound, corr_flux,
 * and resid = b - v in registers, writes ONLY d_env[i] to device memory, and reduces the exact
 * mg_solve_metrics in one kernel launch (eliminating d_v/d_e/d_c allocations and 4x N_gas D2H copies). */
static int mg_residual_and_judge_device(const double *d_x, double *d_env, struct mg_solve_metrics *metrics_out)
{
    const int n_gas = N_gas, n_req = (int)MG_RequestCol.size();
    const long long first_local = MG_TaskRowOffsets[ThisTask], end_local = first_local + n_gas;
    MG_DeviceBytesRequested = 0;
    double *d_xr = mg_device_alloc<double>((size_t)n_req, "mg_graph_residual_xremote");
    long long *d_req_tmp = NULL;
    const long long *d_req = MGd_request_col;
    if(!d_req && n_req > 0) {
        d_req_tmp = mg_device_alloc<long long>((size_t)n_req, "mg_graph_residual_requests");
        d_req = d_req_tmp;
    }
    int failed = MG_DeviceAllocFailed;
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MG_DeviceAllocFailed = 0;
    if(failed) {
        Kokkos::fence("mg_res_judge_fail");
        mg_device_free_unfenced(d_xr); mg_device_free_unfenced(d_req_tmp);
        return 0;
    }
    if(d_req_tmp && n_req > 0) {
        gizmo_gpu_copy_to_device(d_req_tmp, MG_RequestCol.data(), (size_t)n_req * sizeof(long long));
    }
    mg_exchange_values_device(d_x, d_xr);

    const long long *gcol = MGd_col, *goff = MGd_off;
    const double *gq = MGd_q, *d_rhs = MGd_rhs, *d_s = MGd_s;
    const char *d_in_solved = MGd_in_solved_piece;
    MgJudgeAccum loc;
    loc.init();
    Kokkos::parallel_reduce("mg_residual_and_judge", Kokkos::RangePolicy<>(0, n_gas),
        KOKKOS_LAMBDA(const int i, MgJudgeAccum &acc) {
            const long long lend = mg_local_end(gcol, goff[i], goff[i + 1], first_local, end_local);
            const double xi = d_x[i];
            double vi = 0.0, ei = 0.0, ci = 0.0, envi = 0.0;
            for(long long k = goff[i]; k < goff[i + 1]; k++) {
                const double xj = (k < lend) ? d_x[gcol[k] - first_local] : d_xr[mg_lower_bound(d_req, 0, n_req, gcol[k])];
                vi += gq[k] * (xi - xj);
                ei += gq[k] * (fabs(xi) + fabs(xj));
                ci += gq[k] * fabs(xj - xi);
                const double face_flux = (gq[k] - 1.0e-60) * fabs(xj - xi);
                if(face_flux > envi) {envi = face_flux;}
            }
            d_env[i] = envi;
            if(!d_in_solved[i]) {return;}
            const double b = d_rhs[i], s = d_s[i];
            const double r = b - vi;
            acc.sum_r2 += r * r;
            acc.sum_b2 += b * b;
            acc.sum_s2 += s * s;
            acc.sum_corr2 += ci * ci;
            const double excess = DMAX(fabs(r) - 16.0 * DBL_EPSILON * ei, 0.0);
            const double d = s + ci;
            if(d > 0.0) {
                const double ratio = excess / d;
                if(ratio > acc.max_M) {acc.max_M = ratio;}
            } else if(excess > 0.0) {
                acc.unexplained++;
            }
            if(s > 0.0) {
                const double m0 = fabs(b) / s;
                if(m0 > acc.max_M0) {acc.max_M0 = m0;}
            }
        }, loc);
    /* parallel_reduce already synchronized the execution space before returning loc. */
    mg_device_free_unfenced(d_xr); mg_device_free_unfenced(d_req_tmp);

    double sum_loc[4] = {loc.sum_r2, loc.sum_b2, loc.sum_s2, loc.sum_corr2}, sum[4];
    double mx_loc[2] = {loc.max_M, loc.max_M0}, mx[2];
    long long unexplained = 0;
    MPI_Allreduce(sum_loc, sum, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(mx_loc, mx, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&loc.unexplained, &unexplained, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    struct mg_solve_metrics m;
    m.any_rows = (sum[1] > 0.0);
    m.G = m.any_rows ? sqrt(sum[0] / sum[1]) : 0.0;
    m.P = (sum[2] > 0.0) ? sqrt(sum[0] / sum[2]) : 0.0;
    m.P0 = (sum[2] > 0.0) ? sqrt(sum[1] / sum[2]) : 0.0;
    m.M = mx[0]; m.M0 = mx[1]; m.n_unexplained = unexplained;
    m.C = (sum[2] > 0.0) ? sqrt(sum[3] / sum[2]) : 0.0;
    *metrics_out = m;
    return 1;
}


/* ==================================================================================== */
/* Built-in solver (MHD_MODIFIED_GRADIENT_CG_ONLY): SSOR-preconditioned CG on the pinned */
/* system. SSOR acts on the local block only (block-Jacobi between tasks).               */
/* ==================================================================================== */

#ifdef MHD_MODIFIED_GRADIENT_CG_ONLY
/* the end of row i's faces to cells on this task in the host copy of the graph */
static inline long long mg_host_local_end(int i)
{
    const long long first_local = MG_TaskRowOffsets[ThisTask];
    return mg_local_end(MG_HostCol.data(), MG_HostOff[i], MG_HostOff[i+1], first_local, first_local + N_gas);
}

static void mg_ssor_precondition(const double *r, double *z)
{
    const long long first_local = MG_TaskRowOffsets[ThisTask];
    for(int i = 0; i < N_gas; i++) {z[i] = 0;}
    for(int sweep = 0; sweep < 2; sweep++) {   /* forward, then backward */
        for(int ii = 0; ii < N_gas; ii++) {
            int i = (sweep == 0) ? ii : N_gas - 1 - ii;
            if(!MG_RowSolved[i]) continue;
            double sum = r[i];
            long long lend = mg_host_local_end(i);
            for(long long k = MG_HostOff[i]; k < lend; k++) {
                if(mg_column_kept(i, MG_HostCol[k])) {sum += MG_HostQ[k] * z[MG_HostCol[k] - first_local];}
            }
            z[i] = sum / MG_Rows[i].Rdiag;
        }
    }
}

/* y = R_pinned x on solved rows (x is 0 on every unsolved row, so their columns contribute nothing) */
static void mg_apply_pinned(const double *x, double *y)
{
    const long long first_local = MG_TaskRowOffsets[ThisTask];
    mg_exchange_values(x);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int i = 0; i < N_gas; i++) {
        if(!MG_RowSolved[i]) {y[i] = 0; continue;}
        double v = MG_Rows[i].Rdiag * x[i];
        long long lend = mg_host_local_end(i);
        for(long long k = MG_HostOff[i]; k < lend; k++) {v -= MG_HostQ[k] * x[MG_HostCol[k] - first_local];}
        for(long long e = MG_RemoteOff[i]; e < MG_RemoteOff[i+1]; e++) {v -= MG_RemoteQ[e] * MG_ExchangeValues[MG_RemoteSlot[e]];}
        y[i] = v;
    }
}

static double mg_global_dot(const double *a, const double *b)
{
    double loc = 0, glob;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:loc)
#endif
    for(int i = 0; i < N_gas; i++) {loc += a[i] * b[i];}
    MPI_Allreduce(&loc, &glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return glob;
}

/* returns the iteration count; x holds the last iterate (the caller judges it by its true residual) */
static int mg_solve_backend(double *x)
{
    std::vector<double> r(MG_RhsSolved), z((size_t)DMAX(N_gas, 1)), p((size_t)DMAX(N_gas, 1)), Ap((size_t)DMAX(N_gas, 1));
    for(int i = 0; i < N_gas; i++) {x[i] = 0;}
    double bnorm2 = mg_global_dot(r.data(), r.data());
    if(bnorm2 <= 0) {return 0;}
    mg_ssor_precondition(r.data(), z.data());
    p = z;
    double rz = mg_global_dot(r.data(), z.data()), rnorm2 = bnorm2;
    int iter;
    for(iter = 0; iter < MG_CG_MAX_ITER; iter++) {
        mg_apply_pinned(p.data(), Ap.data());
        double pAp = mg_global_dot(p.data(), Ap.data());
        if(!(pAp > 0) || !(rz > 0)) {   /* both are positive for an SPD system and preconditioner; anything else is a breakdown */
            if(ThisTask == 0) {PRINT_WARNING("MG built-in CG broke down at iteration %d (p.Ap = %g, r.z = %g); the iterate is judged by its true residual", iter, pAp, rz);}
            break;
        }
        double alpha = rz / pAp;
        for(int i = 0; i < N_gas; i++) {x[i] += alpha * p[i]; r[i] -= alpha * Ap[i];}
        rnorm2 = mg_global_dot(r.data(), r.data());
        if(rnorm2 <= MG_CG_TOL * MG_CG_TOL * bnorm2) {iter++; break;}
        mg_ssor_precondition(r.data(), z.data());
        double rz_new = mg_global_dot(r.data(), z.data()), beta = rz_new / rz;
        rz = rz_new;
        for(int i = 0; i < N_gas; i++) {p[i] = z[i] + beta * p[i];}
    }
    return iter;
}
#endif /* MHD_MODIFIED_GRADIENT_CG_ONLY */


/* ==================================================================================== */
/* HYPRE: BoomerAMG-preconditioned PCG on the pinned system (default)                    */
/* ==================================================================================== */

#if !defined(MHD_MODIFIED_GRADIENT_CG_ONLY) && !defined(MHD_MODIFIED_GRADIENT_USE_PARDISO)
/* The solver's insertion arrays, derived on the device from the physical graph once each row's
   solved flag and anchor are known: an unsolved row is the equation c_i = 0; a solved row has its
   diagonal and every face except the column of its piece's anchor unknown (this task's columns
   first, then the other tasks', as everywhere). They live until HYPRE has assembled its matrix. */
struct mg_insertion {HYPRE_Int *ncols; HYPRE_BigInt *rows, *cols; HYPRE_Real *vals; long long nnz;};

static int mg_build_insertion(struct mg_insertion *ins)
{
    const int n_gas = N_gas;
    const long long first_local = MG_TaskRowOffsets[ThisTask];
    const int fast_sp = MG_FastSinglePiece;
    const long long sp_anchor = MG_SinglePieceAnchor;
    const char *d_solved = MGd_solved;
    const long long *d_anchor = MGd_anchor;
    const double *d_diag = MGd_diag;
    MG_DeviceBytesRequested = 0;
    long long *d_ioff = mg_device_alloc<long long>((size_t)n_gas + 1, "mg_insert_offsets");
    ins->ncols = mg_device_alloc<HYPRE_Int>((size_t)n_gas, "mg_insert_ncols");
    ins->rows = mg_device_alloc<HYPRE_BigInt>((size_t)n_gas, "mg_insert_rows");
    int failed = MG_DeviceAllocFailed;
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    long long nnz = 0;
    if(!failed) {
        const long long *gcol = MGd_col, *goff = MGd_off;
        HYPRE_Int *ncols = ins->ncols; HYPRE_BigInt *rows = ins->rows;
        Kokkos::parallel_scan("mg_insert_offsets", Kokkos::RangePolicy<>(0, n_gas + 1), KOKKOS_LAMBDA(const int i, long long &partial, const bool final) {
            long long c = 0;
            if(i < n_gas) {
                c = 1;
                if(d_solved[i]) {
                    const long long anc = fast_sp ? sp_anchor : d_anchor[i];
                    for(long long k = goff[i]; k < goff[i+1]; k++) {if(gcol[k] != anc) {c++;}}
                }
                if(final) {ncols[i] = (HYPRE_Int) c; rows[i] = (HYPRE_BigInt)(first_local + i);}
            }
            if(final) {d_ioff[i] = partial;}
            partial += c;
        }, nnz);
    }
    ins->nnz = nnz;
    ins->cols = mg_device_alloc<HYPRE_BigInt>((size_t)nnz, "mg_insert_columns");
    ins->vals = mg_device_alloc<HYPRE_Real>((size_t)nnz, "mg_insert_values");
    failed = MG_DeviceAllocFailed;
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(!failed) {
        const long long *gcol = MGd_col, *goff = MGd_off; const double *gq = MGd_q;
        HYPRE_BigInt *cols = ins->cols; HYPRE_Real *vals = ins->vals;
        Kokkos::parallel_for("mg_insert_fill", Kokkos::RangePolicy<>(0, n_gas), KOKKOS_LAMBDA(const int i) {
            long long p = d_ioff[i];
            cols[p] = (HYPRE_BigInt)(first_local + i); vals[p] = d_diag[i]; p++;
            if(!d_solved[i]) return;
            const long long anc = fast_sp ? sp_anchor : d_anchor[i];
            for(long long k = goff[i]; k < goff[i+1]; k++) {if(gcol[k] != anc) {cols[p] = (HYPRE_BigInt) gcol[k]; vals[p] = -gq[k]; p++;}}
        });
        Kokkos::fence("mg_insert_fill");
    } else {
        Kokkos::fence("mg_insert_fail");
    }
    mg_device_free_unfenced(d_ioff);
    MG_DeviceAllocFailed = 0;
    return !failed;
}

static void mg_free_insertion(struct mg_insertion *ins)
{
    Kokkos::fence("mg_free_insertion");
    mg_device_free_unfenced(ins->ncols); mg_device_free_unfenced(ins->rows);
    mg_device_free_unfenced(ins->cols); mg_device_free_unfenced(ins->vals);
}

/* Under MG_HYPRE_ON_DEVICE, writes the solution directly into caller-owned device array d_x_out
 * (zero full-vector H2D/D2H bounce). Under host HYPRE, writes host array x_host_out. */
static int mg_solve_backend(double *x_host_out, double *d_x_out)
{
    static int hypre_initialized = 0;   /* HYPRE's handle (on a GPU build: device, streams, memory pools) is set up once per run */
    if(!hypre_initialized) {HYPRE_Init(); hypre_initialized = 1;}
    HYPRE_BigInt ilower = (HYPRE_BigInt) MG_TaskRowOffsets[ThisTask], iupper = (HYPRE_BigInt)(MG_TaskRowOffsets[ThisTask] + N_gas - 1);
    struct mg_insertion ins = {NULL, NULL, NULL, NULL, 0};
    if(!mg_build_insertion(&ins)) {   /* every task skips the solve together, so no task waits in a HYPRE collective */
        mg_free_insertion(&ins);
        if(ThisTask == 0) {PRINT_WARNING("MG: device memory for the HYPRE system could not be allocated on some task (task 0 asked for %g MB)", MG_DeviceBytesRequested / (1024. * 1024.));}
        return -1;
    }
#ifdef MG_HYPRE_ON_DEVICE
    (void)x_host_out;
    HYPRE_Int *ncols_in = ins.ncols; HYPRE_BigInt *rows_in = ins.rows, *cols_in = ins.cols; HYPRE_Real *vals_in = ins.vals;
    HYPRE_Real *rhs_in = MGd_rhs_solved;
    HYPRE_Real *x_in = reinterpret_cast<HYPRE_Real *>(d_x_out);
    if(N_gas > 0) {
        const Kokkos::DefaultExecutionSpace exec;
        Kokkos::deep_copy(exec, Kokkos::View<HYPRE_Real *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(x_in, (size_t)N_gas), (HYPRE_Real)0.0);
        exec.fence("mg_hypre_x_zero");
    }
    HYPRE_MemoryLocation prior_location; HYPRE_ExecutionPolicy prior_policy;
    HYPRE_GetMemoryLocation(&prior_location); HYPRE_GetExecutionPolicy(&prior_policy);
    HYPRE_SetMemoryLocation(HYPRE_MEMORY_DEVICE);
    HYPRE_SetExecutionPolicy(HYPRE_EXEC_DEVICE);
#else
    (void)d_x_out;
    std::vector<HYPRE_Real> x_vals((size_t)DMAX(N_gas, 1), 0.0);
    HYPRE_Real *rhs_in = MG_RhsSolved.data(), *x_in = x_vals.data();
    /* a host HYPRE reads host memory: on a device build the insertion arrays come back once */
    std::vector<HYPRE_Int> ncols_host; std::vector<HYPRE_BigInt> rows_host, cols_host; std::vector<HYPRE_Real> vals_host;
    HYPRE_Int *ncols_in = ins.ncols; HYPRE_BigInt *rows_in = ins.rows, *cols_in = ins.cols; HYPRE_Real *vals_in = ins.vals;
    if(!Kokkos::SpaceAccessibility<Kokkos::HostSpace, GIZMO_KOKKOS_DEVICE_SPACE>::accessible) {
        ncols_host.resize((size_t)DMAX(N_gas, 1)); rows_host.resize((size_t)DMAX(N_gas, 1));
        cols_host.resize((size_t)DMAX(ins.nnz, 1LL)); vals_host.resize((size_t)DMAX(ins.nnz, 1LL));
        gizmo_gpu_copy_to_host(ncols_host.data(), ins.ncols, (size_t)N_gas * sizeof(HYPRE_Int));
        gizmo_gpu_copy_to_host(rows_host.data(), ins.rows, (size_t)N_gas * sizeof(HYPRE_BigInt));
        gizmo_gpu_copy_to_host(cols_host.data(), ins.cols, (size_t)ins.nnz * sizeof(HYPRE_BigInt));
        gizmo_gpu_copy_to_host(vals_host.data(), ins.vals, (size_t)ins.nnz * sizeof(HYPRE_Real));
        ncols_in = ncols_host.data(); rows_in = rows_host.data(); cols_in = cols_host.data(); vals_in = vals_host.data();
    }
#endif
#ifdef MG_HYPRE_ON_DEVICE
    /* Drain cached device blocks only when free device HBM is below a conservative
     * nnz-scaled estimate of HYPRE's ParCSR + BoomerAMG workspace need (+ 256 MiB margin). */
    const size_t hypre_need_bytes = (size_t)ins.nnz * 160ULL + (size_t)N_gas * 1024ULL + (256ULL << 20);
    {
        size_t free_b = 0, total_b = 0;
        if(!gizmo_gpu_device_memory(&free_b, &total_b) || free_b < hypre_need_bytes) {
            gizmo_gpu_device_cache_drain();
        }
    }
#endif
    HYPRE_IJMatrix A;
    HYPRE_IJMatrixCreate(MPI_COMM_WORLD, ilower, iupper, ilower, iupper, &A);
    HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
    HYPRE_IJMatrixInitialize(A);
    if(N_gas > 0) {HYPRE_IJMatrixSetValues(A, (HYPRE_Int) N_gas, ncols_in, rows_in, cols_in, vals_in);}
    HYPRE_IJMatrixAssemble(A);
    HYPRE_ParCSRMatrix parcsr_A;
    HYPRE_IJMatrixGetObject(A, (void **)&parcsr_A);
    /* HYPRE holds its own copy of the matrix now: the insertion arrays go, except the row ids the vectors still read */
    Kokkos::fence("mg_hypre_pre_free_ins");
    mg_device_free_unfenced(ins.ncols); mg_device_free_unfenced(ins.cols); mg_device_free_unfenced(ins.vals);
#ifdef MG_HYPRE_ON_DEVICE
    {
        size_t free_b = 0, total_b = 0;
        if(!gizmo_gpu_device_memory(&free_b, &total_b) || free_b < hypre_need_bytes) {
            gizmo_gpu_device_cache_drain();
        }
    }
#endif
#ifndef MG_HYPRE_ON_DEVICE
    ncols_host.clear(); ncols_host.shrink_to_fit(); cols_host.clear(); cols_host.shrink_to_fit(); vals_host.clear(); vals_host.shrink_to_fit();
#endif

    HYPRE_IJVector b_vec, x_vec;
    HYPRE_IJVectorCreate(MPI_COMM_WORLD, ilower, iupper, &b_vec); HYPRE_IJVectorSetObjectType(b_vec, HYPRE_PARCSR); HYPRE_IJVectorInitialize(b_vec);
    HYPRE_IJVectorCreate(MPI_COMM_WORLD, ilower, iupper, &x_vec); HYPRE_IJVectorSetObjectType(x_vec, HYPRE_PARCSR); HYPRE_IJVectorInitialize(x_vec);
    if(N_gas > 0) {
        HYPRE_IJVectorSetValues(b_vec, (HYPRE_Int) N_gas, rows_in, rhs_in);
        HYPRE_IJVectorSetValues(x_vec, (HYPRE_Int) N_gas, rows_in, x_in);
    }
    HYPRE_IJVectorAssemble(b_vec); HYPRE_IJVectorAssemble(x_vec);
    HYPRE_ParVector par_b, par_x;
    HYPRE_IJVectorGetObject(b_vec, (void **)&par_b); HYPRE_IJVectorGetObject(x_vec, (void **)&par_x);

    int reuse = 0;   /* the kept hierarchy serves this solve: decided together, since its setup is collective */
#ifdef MG_KEEP_AMG_HIERARCHY
    int reusable_here = (MG_KeptAMG != NULL) && !MG_KeptAMG_Stale && (MG_KeptAMG_NGas == N_gas) && (MG_KeptAMG_Reuses < MG_AMG_MAX_REUSES) && (MG_KeptAMG_Solved == MG_RowSolved);
    MPI_Allreduce(&reusable_here, &reuse, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(!reuse) {mg_release_kept_amg_hierarchy();}
    HYPRE_Solver precond = reuse ? MG_KeptAMG : NULL;
#else
    HYPRE_Solver precond = NULL;
#endif
#ifdef MG_KEEP_AMG_HIERARCHY
    if(reuse) {HYPRE_BoomerAMGSetSetupType(precond, 0);}   /* setup returns at once; the solve takes the current matrix on the finest level */
    else
#endif
    {
        HYPRE_BoomerAMGCreate(&precond);
        HYPRE_BoomerAMGSetPrintLevel(precond, 0);
        HYPRE_BoomerAMGSetCoarsenType(precond, 8);  /* PMIS coarsening (parallel, low operator complexity on CPU and GPU) */
        HYPRE_BoomerAMGSetRelaxType(precond, 18);   /* l1-scaled Jacobi (strictly SPD for PCG, parallel across OpenMP/GPU) */
#ifndef MG_HYPRE_ON_DEVICE
        HYPRE_BoomerAMGSetAggNumLevels(precond, 1); /* one level of aggressive coarsening: a sparser hierarchy, cheaper to set up and hold, at some more iterations */
#endif
        HYPRE_BoomerAMGSetNumSweeps(precond, 1);
        HYPRE_BoomerAMGSetMaxLevels(precond, 25);
        HYPRE_BoomerAMGSetMaxIter(precond, 1);      /* 1 V-cycle per PCG iteration */
        HYPRE_BoomerAMGSetTol(precond, 0.0);
    }
    HYPRE_Solver solver;
    HYPRE_ParCSRPCGCreate(MPI_COMM_WORLD, &solver);
    int max_iter = MG_CG_MAX_ITER; double tol = MG_CG_TOL;
#ifndef MG_HYPRE_ON_DEVICE
    tol *= MG_HOST_HYPRE_TOL_FACTOR;
#endif
#ifdef MG_KEEP_AMG_HIERARCHY
    if(reuse) {max_iter = DMIN(max_iter, MG_AMG_REUSED_MAX_ITER_FACTOR * MG_KeptAMG_BuildIterations + 1);}
#endif
    HYPRE_PCGSetMaxIter(solver, (HYPRE_Int) max_iter);
    HYPRE_PCGSetTol(solver, (HYPRE_Real) tol);
    HYPRE_PCGSetTwoNorm(solver, 1);
    HYPRE_PCGSetPrintLevel(solver, 0);
    HYPRE_PCGSetPrecond(solver, (HYPRE_PtrToSolverFcn) HYPRE_BoomerAMGSolve, (HYPRE_PtrToSolverFcn) HYPRE_BoomerAMGSetup, precond);
    HYPRE_ParCSRPCGSetup(solver, parcsr_A, par_b, par_x);
    HYPRE_ParCSRPCGSolve(solver, parcsr_A, par_b, par_x);
    HYPRE_Int num_iterations;
    HYPRE_PCGGetNumIterations(solver, &num_iterations);
    if(N_gas > 0) {HYPRE_IJVectorGetValues(x_vec, (HYPRE_Int) N_gas, rows_in, x_in);}
    HYPRE_ClearAllErrors();   /* the outcome is judged by the true residual, not HYPRE's flags */

    HYPRE_ParCSRPCGDestroy(solver);
#ifdef MG_KEEP_AMG_HIERARCHY
    if(reuse) {   /* a kept hierarchy that needs half again the iterations it was built with is rebuilt at the next solve */
        MG_KeptAMG_Reuses++;
        if(num_iterations > 1.5 * MG_KeptAMG_BuildIterations) {MG_KeptAMG_Reuses = MG_AMG_MAX_REUSES;}
    } else {MG_KeptAMG = precond; MG_KeptAMG_NGas = N_gas; MG_KeptAMG_Reuses = 0; MG_KeptAMG_BuildIterations = (int) num_iterations; MG_KeptAMG_Solved = MG_RowSolved;}
#else
    HYPRE_BoomerAMGDestroy(precond);
#endif
    MG_LastSolveReusedAMG = reuse;
    HYPRE_IJMatrixDestroy(A);
    HYPRE_IJVectorDestroy(b_vec);
    HYPRE_IJVectorDestroy(x_vec);
#ifdef MG_HYPRE_ON_DEVICE
    HYPRE_SetMemoryLocation(prior_location);
    HYPRE_SetExecutionPolicy(prior_policy);
    mg_free_insertion(&ins);
#else
    mg_free_insertion(&ins);
    for(int i = 0; i < N_gas; i++) {x_host_out[i] = MG_RowSolved[i] ? x_vals[i] : 0;}
#endif
    return (int) num_iterations;
}
#endif


/* ==================================================================================== */
/* MKL PARDISO direct solver on rank 0 (MHD_MODIFIED_GRADIENT_USE_PARDISO)               */
/* ==================================================================================== */

#ifdef MHD_MODIFIED_GRADIENT_USE_PARDISO
static int mg_solve_backend(double *x)
{
    /* the pinned system as upper-triangle CSR rows with sorted columns (the symmetric PARDISO input format) */
    std::vector<int> row_ptr(1, 0), col_idx;
    std::vector<double> vals;
    for(int i = 0; i < N_gas; i++) {
        long long gi = mg_global_row(ThisTask, i);
        std::vector<std::pair<long long, double>> row;
        row.push_back({gi, MG_RowSolved[i] ? MG_Rows[i].Rdiag : 1.0});
        if(MG_RowSolved[i]) {
            for(long long k = MG_HostOff[i]; k < MG_HostOff[i+1]; k++) {
                long long g = MG_HostCol[k];
                if(g > gi && mg_column_kept(i, g)) {row.push_back({g, -MG_HostQ[k]});}
            }
        }
        std::sort(row.begin(), row.end());
        for(auto &e : row) {col_idx.push_back((int) e.first); vals.push_back(e.second);}
        row_ptr.push_back((int) col_idx.size());
    }
    {   /* PARDISO's interface and the gather to rank 0 index the whole system with 32-bit ints */
        long long size_local[2] = {N_gas, (long long) col_idx.size()}, size_global[2] = {0, 0};
        MPI_Allreduce(size_local, size_global, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if(size_global[0] > INT_MAX || size_global[1] > INT_MAX)
        {
            if(ThisTask == 0) {printf("MG PARDISO: the system has %lld rows and %lld non-zeros, more than its 32-bit indexing allows. Build without MHD_MODIFIED_GRADIENT_USE_PARDISO to use the distributed solver.\n", size_global[0], size_global[1]);}
            endrun(990514);
            gizmo_exit_bad_stop_if_requested("mg:pardiso_too_large");
        }
    }
    int my_rows = N_gas, my_nnz = (int) col_idx.size();
    std::vector<int> all_rows(NTask), all_nnz(NTask), disp_rows(NTask), disp_nnz(NTask);
    MPI_Gather(&my_rows, 1, MPI_INT, all_rows.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(&my_nnz, 1, MPI_INT, all_nnz.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    int n_global = 0, nnz_global = 0;
    if(ThisTask == 0) {for(int t = 0; t < NTask; t++) {disp_rows[t] = n_global; disp_nnz[t] = nnz_global; n_global += all_rows[t]; nnz_global += all_nnz[t];}}
    std::vector<int> g_row_counts((size_t)DMAX(n_global, 1)), g_col((size_t)DMAX(nnz_global, 1));
    std::vector<double> g_val((size_t)DMAX(nnz_global, 1)), g_rhs((size_t)DMAX(n_global, 1)), g_x((size_t)DMAX(n_global, 1), 0.0);
    std::vector<int> row_counts((size_t)DMAX(N_gas, 1));
    for(int i = 0; i < N_gas; i++) {row_counts[i] = row_ptr[i+1] - row_ptr[i];}
    MPI_Gatherv(row_counts.data(), my_rows, MPI_INT, g_row_counts.data(), all_rows.data(), disp_rows.data(), MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gatherv(col_idx.data(), my_nnz, MPI_INT, g_col.data(), all_nnz.data(), disp_nnz.data(), MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gatherv(vals.data(), my_nnz, MPI_DOUBLE, g_val.data(), all_nnz.data(), disp_nnz.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gatherv(MG_RhsSolved.data(), my_rows, MPI_DOUBLE, g_rhs.data(), all_rows.data(), disp_rows.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if(ThisTask == 0 && n_global > 0) {
        std::vector<MKL_INT> ia((size_t)n_global + 1), ja((size_t)nnz_global);
        ia[0] = 1; for(int r = 0; r < n_global; r++) {ia[r+1] = ia[r] + g_row_counts[r];}
        for(int k = 0; k < nnz_global; k++) {ja[k] = g_col[k] + 1;}   /* 1-based */
        void *pt[64]; for(int k = 0; k < 64; k++) pt[k] = NULL;
        MKL_INT iparm[64]; for(int k = 0; k < 64; k++) iparm[k] = 0;
        MKL_INT maxfct = 1, mnum = 1, mtype = 2 /* real symmetric positive definite (pinned) */, phase, nrhs = 1, msglvl = 0, error = 0, perm_dummy, N = n_global;
        iparm[0] = 1; iparm[1] = 2; iparm[7] = 0; iparm[9] = 13;
        phase = 13; /* analysis, factorization, solve */
        PARDISO(pt, &maxfct, &mnum, &mtype, &phase, &N, g_val.data(), ia.data(), ja.data(), &perm_dummy, &nrhs, iparm, &msglvl, g_rhs.data(), g_x.data(), &error);
        if(error != 0) {PRINT_WARNING("MG PARDISO error %d; the solve is judged by its residual below", (int)error);}
        phase = -1;
        PARDISO(pt, &maxfct, &mnum, &mtype, &phase, &N, g_val.data(), ia.data(), ja.data(), &perm_dummy, &nrhs, iparm, &msglvl, g_rhs.data(), g_x.data(), &error);
    }
    MPI_Scatterv(g_x.data(), all_rows.data(), disp_rows.data(), MPI_DOUBLE, x, my_rows, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    for(int i = 0; i < N_gas; i++) {if(!MG_RowSolved[i]) {x[i] = 0;}}
    return 1;
}
#endif /* MHD_MODIFIED_GRADIENT_USE_PARDISO */


/* ==================================================================================== */
/* Public entry point                                                                     */
/* ==================================================================================== */

/* An accepted solve replaces the coefficients, the piece tokens and the envelopes together; anything else leaves the last accepted set. */
struct mg_pre_mg_ghost_payload {
    Mat3<MyDouble> grad_B;
    int flag_cg;
};

static void mg_pre_mg_device_callback_failure(const char *reason)
{
    try {
        Kokkos::fence("mg_pre_mg_callback_recover");
    } catch(const std::exception &e) {
        char msg[256];
        snprintf(msg, sizeof(msg), "mg_pre_mg device callback: recovery fence failed: %s", e.what());
        gizmo_fatal_hard_exit_reviewed(90009001, msg, __FILE__, __LINE__, __FUNCTION__);
    } catch(...) {
        gizmo_fatal_hard_exit_reviewed(90009001, "mg_pre_mg device callback: recovery fence failed",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    gizmo_request_controlled_stop(90009001, reason, __FILE__, __LINE__, __FUNCTION__);
}

static void mg_pre_mg_pack(int index, char *dst)
{
    mg_pre_mg_ghost_payload p = {};
    if(index < N_gas && P[index].Type == 0) {
        p.grad_B = CellP[index].Gradients.B;
        p.flag_cg = CellP[index].FlagForConstrainedGradients;
    }
    memcpy(dst, &p, sizeof(p));
}

static void mg_pre_mg_unpack(int index, const char *src)
{
    if(P[index].Type != 0) {return;}
    mg_pre_mg_ghost_payload p;
    memcpy(&p, src, sizeof(p));
    CellP[index].Gradients.B = p.grad_B;
    CellP[index].FlagForConstrainedGradients = p.flag_cg;
}

static int mg_pre_mg_pack_device(const int *d_slots, char *d_buf, int n, size_t rb)
{
    if(rb != sizeof(mg_pre_mg_ghost_payload) || !mg_particle_storage_is_device_resident()) {return 0;}
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    using namespace particle_arena;
    auto phase = device_begin(fields(FG_GEOM) | fields(FG_GRAD), 0, "mg_pre_mg_pack");
    const struct particle_data *P_d = phase.p;
    const struct gas_cell_data *C_d = phase.cell;
    const int n_gas = N_gas;
    mg_pre_mg_ghost_payload *dst_arr = reinterpret_cast<mg_pre_mg_ghost_payload *>(d_buf);
    try {
        Kokkos::parallel_for("mg_pre_mg_pack_device", Kokkos::RangePolicy<>(0, n), KOKKOS_LAMBDA(const int k) {
            const int i = d_slots[k];
            dst_arr[k] = {};
            if(i >= 0 && i < n_gas && P_d[i].Type == 0) {
                dst_arr[k].grad_B = C_d[i].Gradients.B;
                dst_arr[k].flag_cg = C_d[i].FlagForConstrainedGradients;
            }
        });
        device_end(phase);
        Kokkos::fence("mg_pre_mg_pack_fence");
    } catch(const std::exception &e) {
        if(phase.p) {device_end(phase);}
        char msg[256];
        snprintf(msg, sizeof(msg), "mg_pre_mg_pack_device: kernel launch/fence failed: %s", e.what());
        mg_pre_mg_device_callback_failure(msg);
        return -1;
    } catch(...) {
        if(phase.p) {device_end(phase);}
        mg_pre_mg_device_callback_failure("mg_pre_mg_pack_device: kernel launch/fence failed");
        return -1;
    }
    return 1;
}

static int mg_pre_mg_unpack_device(const int *d_slots, const char *d_buf, int n, size_t rb,
                                   const int *, int)
{
    if(rb != sizeof(mg_pre_mg_ghost_payload) || !mg_particle_storage_is_device_resident()) {return 0;}
    if(n == -2) {
        try {
            Kokkos::fence("mg_pre_mg_unpack_drain");
        } catch(const std::exception &e) {
            char msg[256];
            snprintf(msg, sizeof(msg), "mg_pre_mg_unpack_device: drain fence failed: %s", e.what());
            mg_pre_mg_device_callback_failure(msg);
            return 0;
        } catch(...) {
            mg_pre_mg_device_callback_failure("mg_pre_mg_unpack_device: drain fence failed");
            return 0;
        }
        return 1;
    }
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    using namespace particle_arena;
    auto phase = device_begin(fields(FG_GEOM), fields(FG_GRAD), "mg_pre_mg_unpack");
    const struct particle_data *P_d = phase.p;
    struct gas_cell_data *C_d = phase.cell;
    const mg_pre_mg_ghost_payload *src = reinterpret_cast<const mg_pre_mg_ghost_payload *>(d_buf);
    try {
        Kokkos::parallel_for("mg_pre_mg_unpack_device", Kokkos::RangePolicy<>(0, n), KOKKOS_LAMBDA(const int k) {
            const int i = d_slots[k];
            if(i >= 0 && P_d[i].Type == 0) {
                C_d[i].Gradients.B = src[k].grad_B;
                C_d[i].FlagForConstrainedGradients = src[k].flag_cg;
            }
        });
        device_end(phase);
        Kokkos::fence("mg_pre_mg_unpack_fence");
    } catch(const std::exception &e) {
        if(phase.p) {device_end(phase);}
        char msg[256];
        snprintf(msg, sizeof(msg), "mg_pre_mg_unpack_device: kernel launch/fence failed: %s", e.what());
        mg_pre_mg_device_callback_failure(msg);
        return 0;
    } catch(...) {
        if(phase.p) {device_end(phase);}
        mg_pre_mg_device_callback_failure("mg_pre_mg_unpack_device: kernel launch/fence failed");
        return 0;
    }
    return 1;
}

static void mg_commit_solution_device(const double *d_x, const double *d_env)
{
    const int n_gas = N_gas;
    const long long first_local = MG_TaskRowOffsets[ThisTask];
    const int fast_sp = MG_FastSinglePiece;
    const long long sp_label = MG_SinglePieceLabel;
    const long long *goff = MGd_off;
    const long long *d_piece = MGd_piece;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    if(mg_use_device_pipeline() && n_gas > 0 && d_x && d_env && (fast_sp || d_piece)) {
        using namespace particle_arena;
        auto phase = device_begin(fields(FG_GEOM) | fields(FG_HYDRO_PRIM), fields(FG_GRAD), "mg_commit_solution_gpu");
        const struct particle_data *P_d = phase.p; struct gas_cell_data *C_d = phase.cell;
        Kokkos::parallel_for("mg_commit_solution_gpu", Kokkos::RangePolicy<>(0, n_gas), KOKKOS_LAMBDA(const int i) {
            const bool in_graph = mg_cell_in_graph(P_d[i], C_d[i]);
            const long long piece_lbl = (goff[i + 1] == goff[i]) ? (first_local + i) : (fast_sp ? sp_label : d_piece[i]);
            C_d[i].MG_cgcoeff = in_graph ? d_x[i] : 0;
            C_d[i].MG_piece_token = in_graph ? (piece_lbl + 1) : 0;
            C_d[i].MG_envelope = in_graph ? d_env[i] : 0;
        });
        device_end(phase);
        Kokkos::fence("mg_commit_solution_gpu_fence");
#ifdef MHD_MODIFIED_GRADIENT_RELATIVE_FIELD_WEIGHT
        All.MG_RelativeFieldInvMeanB2 = MG_CandidateInvMeanB2;
        GIZMO_GPU_ENSURE_ALL_FRESH();
#endif
        return;
    }
#endif
    /* Host commit fallback: materialize x, envelope, and piece tokens cleanly on host. */
    std::vector<double> x_h((size_t)DMAX(n_gas, 1), 0.0), env_h((size_t)DMAX(n_gas, 1), 0.0);
    if(n_gas > 0 && d_x && d_env) {
        gizmo_gpu_copy_to_host(x_h.data(), d_x, (size_t)n_gas * sizeof(double));
        gizmo_gpu_copy_to_host(env_h.data(), d_env, (size_t)n_gas * sizeof(double));
    }
    mg_populate_host_pieces();
    particle_arena::layout_drain("mg_commit_solution_host");
    for(int i = 0; i < n_gas; i++) {
        bool in_graph = mg_cell_in_graph(P[i], CellP[i]);
        CellP[i].MG_cgcoeff = in_graph ? x_h[i] : 0;
        CellP[i].MG_piece_token = in_graph ? (MG_Rows[i].piece + 1) : 0;
        CellP[i].MG_envelope = in_graph ? env_h[i] : 0;
    }
    gpu_particles_arena_invalidate();
#ifdef MHD_MODIFIED_GRADIENT_RELATIVE_FIELD_WEIGHT
    All.MG_RelativeFieldInvMeanB2 = MG_CandidateInvMeanB2;   /* the normalisation these coefficients were solved with */
    GIZMO_GPU_ENSURE_ALL_FRESH();
#endif
}

void mg_gradient_correction_calc(void)
{
    if(ThisTask == 0) PRINT_STATUS("Computing MG gradient correction (exact div(B)=0) ...");

    /* the right-hand side reads neighbour gradients, which ghosts carry only after this refresh */
    static const struct ghost_compact_record pre_mg_rec = {
        sizeof(mg_pre_mg_ghost_payload), mg_pre_mg_pack, mg_pre_mg_unpack, NULL, NULL,
        mg_pre_mg_pack_device, mg_pre_mg_unpack_device
    };
    gizmo_hydro_corridor_refresh_ghost_values_compact("pre_mg", &pre_mg_rec);
    if(NTask > 1 && !ghost_pool_is_live()) {
        PRINT_WARNING("MG solve reached without a ghost pool: the matrix would be missing every cross-task face");
        endrun(8804);
        return;
    }
    GIZMO_GPU_ENSURE_ALL_FRESH();

    MG_Rows = NULL;
    MG_HostRowsPopulated = 0;
    MG_TaskRowOffsets.assign(NTask + 1, 0);
    {long long my_rows = N_gas, offset = 0; MPI_Exscan(&my_rows, &offset, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD); if(ThisTask == 0) {offset = 0;}
     MPI_Allgather(&offset, 1, MPI_LONG_LONG, MG_TaskRowOffsets.data(), 1, MPI_LONG_LONG, MPI_COMM_WORLD);
     long long total = 0; MPI_Allreduce(&my_rows, &total, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD); MG_TaskRowOffsets[NTask] = total;}

    /* The corridor's CSR is the MG graph when its rows are every local gas cell (an all-active
       step); otherwise build one over every local gas cell on the corridor's all-gas pool.
       On GPU builds, keep both row selection and CSR strictly device-resident (zero XNACK host
       scan of P[] and zero host CSR D2H copy). */
    const bool dev_pipe = mg_use_device_pipeline();
    int n_eligible = 0;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    if(dev_pipe && N_gas > 0) {
        using namespace particle_arena;
        auto phase = device_begin(fields(FG_GEOM), 0, "mg_count_eligible");
        const struct particle_data *P_d = phase.p;
        Kokkos::parallel_reduce("mg_count_eligible", Kokkos::RangePolicy<>(0, N_gas), KOKKOS_LAMBDA(const int i, int &count) {
            if(P_d[i].Type == 0 && P_d[i].Mass > 0) {count++;}
        }, n_eligible);
        device_end(phase);
    } else
#endif
    {for(int i = 0; i < N_gas; i++) {if(P[i].Type == 0 && P[i].Mass > 0) {n_eligible++;}}}
    struct mg_csr csr = {NULL, NULL, NULL, 0, NULL, NULL, NULL};
    const gpu_neighbor_list_t *corridor_device = NULL;
    int reuse = (gizmo_hydro_corridor_csr_arrays(&csr.rows, &csr.n_rows, &csr.offsets, &csr.neighbors, &corridor_device) && csr.n_rows == n_eligible) ? 1 : 0, reuse_all = 0;
    MPI_Allreduce(&reuse, &reuse_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    neighbor_list_t private_list = {NULL, NULL, 0, 0};
    gpu_neighbor_list_t private_device = {NULL, NULL, NULL, 0, 0};
    int *private_rows = NULL;
    const gpu_neighbor_list_t *device_list = corridor_device;
    if(reuse_all) {
        const bool corridor_dev_ok = (corridor_device != NULL)
            && (corridor_device->num_active == csr.n_rows)
            && (csr.n_rows == 0 || (corridor_device->d_active && corridor_device->offsets))
            && (corridor_device->total_pairs == 0 || corridor_device->neighbors);
        if(!corridor_dev_ok) {
            if(!gizmo_sym_ensure_host_csr()) {MG_DeviceAllocFailed = 1;}
            csr.neighbors = gizmo_sym_neighbor_list.neighbors;
        }
    } else {
        bool built_device_only = false;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
        if(dev_pipe) {
            int *d_priv_rows = (n_eligible > 0) ? mg_device_alloc<int>((size_t)n_eligible, "mg_allgas_d_rows") : NULL;
            if(!MG_DeviceAllocFailed) {
                if(n_eligible > 0) {
                    using namespace particle_arena;
                    auto phase = device_begin(fields(FG_GEOM), 0, "mg_fill_eligible");
                    const struct particle_data *P_d = phase.p;
                    int scanned = 0;
                    Kokkos::parallel_scan("mg_fill_eligible", Kokkos::RangePolicy<>(0, N_gas),
                        KOKKOS_LAMBDA(const int i, int &pos, const bool final) {
                            const int ok = (P_d[i].Type == 0 && P_d[i].Mass > 0) ? 1 : 0;
                            if(final && ok) {d_priv_rows[pos] = i;}
                            pos += ok;
                        }, scanned);
                    device_end(phase);
                }
                gpu_build_symmetric_neighbor_list(P, NumPart, /*active_indices=*/NULL, n_eligible, &private_list,
                                                  1.0, 0, &private_device, /*copy_host_neighbors=*/0,
                                                  /*raw_radii_out=*/NULL, /*device_active_indices=*/d_priv_rows);
                Kokkos::fence("mg_allgas_d_rows_free");
                mg_device_free_unfenced(d_priv_rows);
                csr.n_rows = n_eligible;
                csr.rows = NULL; csr.offsets = NULL; csr.neighbors = NULL;
                device_list = &private_device;
                built_device_only = true;
            } else {
                mg_device_free(d_priv_rows);
                MG_DeviceAllocFailed = 0;
            }
        }
#endif
        if(!built_device_only) {
            private_rows = (int *) mymalloc("mg_allgas_rows", (size_t)DMAX(n_eligible, 1) * sizeof(int));
            csr.n_rows = 0;
            for(int i = 0; i < N_gas; i++) {if(P[i].Type == 0 && P[i].Mass > 0) {private_rows[csr.n_rows++] = i;}}
            gpu_build_symmetric_neighbor_list(P, NumPart, private_rows, csr.n_rows, &private_list, 1.0, 0, &private_device);
            csr.rows = private_rows; csr.offsets = private_list.offsets; csr.neighbors = private_list.neighbors;
            device_list = &private_device;
        }
    }
    /* The device copy built with this list (the corridor's, or the private one); without one,
       stage from the host copy without ever dereferencing NULL csr.offsets. */
    int *staged_rows = NULL; int64_t *staged_offsets = NULL; int *staged_neighbors = NULL;
    const bool device_csr_ok = (device_list != NULL)
        && (device_list->num_active == csr.n_rows)
        && (csr.n_rows == 0 || (device_list->d_active && device_list->offsets))
        && (device_list->total_pairs == 0 || device_list->neighbors);
    const long long n_pairs = device_csr_ok
        ? (long long)device_list->total_pairs
        : ((csr.n_rows > 0 && csr.offsets) ? (long long)csr.offsets[csr.n_rows] : 0);
    if(device_csr_ok) {
        csr.d_rows = device_list->d_active; csr.d_offsets = device_list->offsets; csr.d_neighbors = device_list->neighbors;
    } else if(csr.rows && csr.offsets) {
        staged_rows = mg_device_alloc<int>((size_t)csr.n_rows, "mg_graph_staged_rows");
        staged_offsets = mg_device_alloc<int64_t>((size_t)csr.n_rows + 1, "mg_graph_staged_offsets");
        staged_neighbors = mg_device_alloc<int>((size_t)n_pairs, "mg_graph_staged_neighbors");
        if(!MG_DeviceAllocFailed) {
            if(csr.n_rows > 0) {
                gizmo_gpu_copy_to_device(staged_rows, csr.rows, (size_t)csr.n_rows * sizeof(int));
                gizmo_gpu_copy_to_device(staged_offsets, csr.offsets, (size_t)(csr.n_rows + 1) * sizeof(int64_t));
            }
            if(n_pairs > 0) {gizmo_gpu_copy_to_device(staged_neighbors, csr.neighbors, (size_t)n_pairs * sizeof(int));}
        }
        csr.d_rows = staged_rows; csr.d_offsets = staged_offsets; csr.d_neighbors = staged_neighbors;
    } else {
        MG_DeviceAllocFailed = 1;
    }

    int stop_code = 0;
    if(!mg_build_graph(&csr, n_pairs)) {
        if(ThisTask == 0) {PRINT_WARNING("MG matrix: device memory for the face graph could not be allocated on some task (task 0 asked for %g MB)", MG_DeviceBytesRequested / (1024. * 1024.));}
        stop_code = 8805;
    }
    if(staged_rows || staged_offsets || staged_neighbors) {
        Kokkos::fence("mg_staged_csr_free");
        mg_device_free_unfenced(staged_rows); mg_device_free_unfenced(staged_offsets); mg_device_free_unfenced(staged_neighbors);
    }
    gpu_ngb_list_free(&private_device);
    if(!reuse_all) {
        if(private_list.offsets || private_list.neighbors) {free_neighbor_list(&private_list);}
        if(private_rows) {myfree(private_rows); private_rows = NULL;}
    }

    if(!stop_code) {mg_setup_exchange();}
    if(!stop_code) {
        long long asymmetric = mg_count_asymmetric_entries();
        if(asymmetric > 0) {
            if(ThisTask == 0) {PRINT_WARNING("MG matrix is not symmetric: %lld entries have no matching reverse entry -- the face graph is incomplete or one-sided", asymmetric);}
            stop_code = 8801;
        }
    }
    struct mg_piece_graph_report pieces = {0, 0, 0, 1, 0, 1};
    std::vector<long long> multi_piece_anchors;
    if(!stop_code) {   /* labelling and anchors assume every link has its reverse */
        pieces = mg_label_pieces();
        if(!pieces.ok) {
            if(ThisTask == 0) {PRINT_WARNING("MG piece labelling: device memory could not be allocated on some task (task 0 asked for %g MB)", MG_DeviceBytesRequested / (1024. * 1024.));}
            stop_code = 8805;
        } else {
            mg_select_anchors(multi_piece_anchors);
        }
    }

    /* Per non-trivial piece: sum b against sum s (b telescopes to roundoff over a closed piece),
       and ||b|| against ||s|| (the noise floor). Edge-less rows have Rdiag=b=s=0 and are solved=0. */
    long long n_floor_pieces = 0;
    double worst_imbalance = 0;
    const int n_gas = N_gas;
    const long long first_local = MG_TaskRowOffsets[ThisTask];
    const size_t M = MG_LocalPieceLabels.size();
#if defined(MG_HYPRE_ON_DEVICE) && !defined(MG_KEEP_AMG_HIERARCHY)
    const bool need_host_solved = false;
#else
    const bool need_host_solved = true;
#endif
    if(need_host_solved) {
        MG_RowSolved.assign((size_t)DMAX(n_gas, 1), 0);
        MG_RhsSolved.assign((size_t)DMAX(n_gas, 1), 0.0);
        MG_RowInSolvedPiece.assign((size_t)DMAX(n_gas, 1), 0);
    }

    if(!stop_code) {
        long long floor_loc = 0, nonfinite_loc = 0, nonfinite_coeff = 0;
        double imbalance_loc = 0;
        std::vector<double> piece_tot;

        if(MG_FastSinglePiece) {
            piece_tot.assign(M * 5u, 0.0);
            if(n_gas > 0) {
                const long long *goff = MGd_off;
                const double *d_rdiag = MGd_rdiag, *d_rhs = MGd_rhs, *d_s = MGd_s;
                MgSinglePieceNorms norms;
                norms.init();
                Kokkos::parallel_reduce("mg_single_piece_norms", Kokkos::RangePolicy<>(0, n_gas),
                    KOKKOS_LAMBDA(const int i, MgSinglePieceNorms &acc) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                        const double r = d_rdiag[i], b = d_rhs[i], s = d_s[i];
                        if(!isfinite(r) || !isfinite(b) || !isfinite(s)) {acc.nonfinite++;}
                        if(goff[i + 1] == goff[i]) {return;}
                        const double b2 = b * b;
                        const double s2 = s * s;
                        acc.sum_b = mg_dd_add(acc.sum_b, b);
                        acc.sum_s = mg_dd_add(acc.sum_s, s);
                        acc.sum_b2 = mg_dd_add(acc.sum_b2, b2);
                        acc.sum_s2 = mg_dd_add(acc.sum_s2, s2);
                        acc.count += 1.0;
                    }, norms);
                nonfinite_loc = norms.nonfinite;
                if(M == 1) {
                    piece_tot[0] = norms.sum_b.hi + norms.sum_b.lo;
                    piece_tot[1] = norms.sum_s.hi + norms.sum_s.lo;
                    piece_tot[2] = norms.sum_b2.hi + norms.sum_b2.lo;
                    piece_tot[3] = norms.sum_s2.hi + norms.sum_s2.lo;
                    piece_tot[4] = norms.count;
                }
            }
            mg_exchange_piece_table(5, MG_LocalPieceLabels, piece_tot, MG_PIECE_SUM);

            const bool sp_below_floor = (M == 1) ? (piece_tot[2] <= MG_NOISE_FLOOR * MG_NOISE_FLOOR * piece_tot[3]) : true;
            if(M == 1 && mg_row_owner(MG_SinglePieceLabel) == ThisTask) {
                if(piece_tot[1] > 0.0) {imbalance_loc = DMAX(imbalance_loc, fabs(piece_tot[0]) / piece_tot[1]);}
                if(sp_below_floor) {
                    const int root_i = (int)(MG_SinglePieceLabel - first_local);
                    if(root_i >= 0 && root_i < n_gas) {
                        double root_rdiag = 0.0;
                        gizmo_gpu_copy_to_host(&root_rdiag, MGd_rdiag + root_i, sizeof(double));
                        if(root_rdiag > 1.0e-60) {floor_loc++;}
                    }
                }
            }

            MG_DeviceBytesRequested = 0;
            MGd_solved = mg_device_alloc<char>((size_t)n_gas, "mg_row_solved");
            MGd_in_solved_piece = mg_device_alloc<char>((size_t)n_gas, "mg_row_in_solved");
            MGd_diag = mg_device_alloc<double>((size_t)n_gas, "mg_row_diag");
#if defined(MG_HYPRE_ON_DEVICE)
            MGd_rhs_solved = mg_device_alloc<HYPRE_Real>((size_t)n_gas, "mg_row_rhs_solved");
#endif
            int alloc_fail = MG_DeviceAllocFailed;
            MPI_Allreduce(MPI_IN_PLACE, &alloc_fail, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            MG_DeviceAllocFailed = 0;
            if(alloc_fail) {
                stop_code = 8805;
            } else {
                const long long *goff = MGd_off;
                const double *d_rdiag = MGd_rdiag;
#if defined(MG_HYPRE_ON_DEVICE)
                const double *d_rhs = MGd_rhs;
                HYPRE_Real *d_rhss = MGd_rhs_solved;
#endif
                char *d_sol = MGd_solved, *d_insp = MGd_in_solved_piece;
                double *d_dg = MGd_diag;
                const long long anc = MG_SinglePieceAnchor;
                const char in_sp = sp_below_floor ? (char)0 : (char)1;
                Kokkos::parallel_for("mg_classify_rows_fast", Kokkos::RangePolicy<>(0, n_gas), KOKKOS_LAMBDA(const int i) {
                    const bool has_e = (goff[i + 1] > goff[i]);
                    const bool is_anc = ((first_local + i) == anc);
                    const char insp = has_e ? in_sp : (char)0;
                    const char sol = (has_e && (d_rdiag[i] > 1.0e-60) && !is_anc && in_sp) ? (char)1 : (char)0;
                    d_insp[i] = insp;
                    d_sol[i] = sol;
                    d_dg[i] = sol ? d_rdiag[i] : 1.0;
#if defined(MG_HYPRE_ON_DEVICE)
                    d_rhss[i] = sol ? (HYPRE_Real)d_rhs[i] : (HYPRE_Real)0.0;
#endif
                });
                if(need_host_solved) {
                    mg_ensure_host_row_scalars();
                    mg_populate_host_pieces();
                    if(n_gas > 0) {
                        gizmo_gpu_copy_to_host(MG_RowSolved.data(), MGd_solved, (size_t)n_gas * sizeof(char));
                        gizmo_gpu_copy_to_host(MG_RowInSolvedPiece.data(), MGd_in_solved_piece, (size_t)n_gas * sizeof(char));
                    }
                    for(int i = 0; i < n_gas; i++) {
                        MG_Rows[i].anchor = MG_HasEdge[i] ? MG_SinglePieceAnchor : (first_local + i);
                        MG_RhsSolved[i] = MG_RowSolved[i] ? MG_Rows[i].rhs : 0.0;
                    }
                }
            }
        } else {
            /* Multi-piece rank (M > 1): dense MG_RowPieceSlot reduction (zero per-row hash lookups). */
            mg_ensure_host_row_scalars();
            std::vector<double> v((size_t)5 * DMAX(n_gas, 1), 0.0);
            for(int i = 0; i < n_gas; i++) {
                double b = MG_Rows[i].rhs, s = MG_Rows[i].flux_scale;
                v[5 * i] = b; v[5 * i + 1] = s; v[5 * i + 2] = b * b; v[5 * i + 3] = s * s; v[5 * i + 4] = 1.0;
            }
            mg_piece_reduce_multi_host(5, v.data(), piece_tot, MG_PIECE_SUM);
            std::vector<char> host_solved((size_t)DMAX(n_gas, 1), 0), host_in_sp((size_t)DMAX(n_gas, 1), 0);
            std::vector<double> host_diag((size_t)DMAX(n_gas, 1), 1.0);
            std::vector<long long> host_anchor((size_t)DMAX(n_gas, 1), 0), host_piece((size_t)DMAX(n_gas, 1), 0);
#if defined(MG_HYPRE_ON_DEVICE)
            std::vector<HYPRE_Real> host_rhs_solved((size_t)DMAX(n_gas, 1), (HYPRE_Real)0.0);
#endif
            for(int i = 0; i < n_gas; i++) {
                const int s = MG_RowPieceSlot[i];
                const bool labels_piece = (MG_Rows[i].piece == first_local + i);
                const bool anchor = (MG_Rows[i].anchor == first_local + i);
                const bool below_floor = (s < 0) ? true : (piece_tot[5 * s + 2] <= MG_NOISE_FLOOR * MG_NOISE_FLOOR * piece_tot[5 * s + 3]);
                if(!isfinite(MG_Rows[i].Rdiag) || !isfinite(MG_Rows[i].rhs) || !isfinite(MG_Rows[i].flux_scale)) {nonfinite_loc++;}
                if(s >= 0 && labels_piece && piece_tot[5 * s + 1] > 0) {imbalance_loc = DMAX(imbalance_loc, fabs(piece_tot[5 * s]) / piece_tot[5 * s + 1]);}
                if(labels_piece && below_floor && MG_Rows[i].Rdiag > 1.0e-60) {floor_loc++;}
                host_in_sp[i] = below_floor ? (char)0 : (char)1;
                host_solved[i] = ((MG_Rows[i].Rdiag > 1.0e-60) && !anchor && !below_floor) ? (char)1 : (char)0;
                host_diag[i] = host_solved[i] ? MG_Rows[i].Rdiag : 1.0;
                host_anchor[i] = MG_Rows[i].anchor;
                host_piece[i] = MG_Rows[i].piece;
#if defined(MG_HYPRE_ON_DEVICE)
                host_rhs_solved[i] = host_solved[i] ? (HYPRE_Real)MG_Rows[i].rhs : (HYPRE_Real)0.0;
#endif
                if(need_host_solved) {
                    MG_RowInSolvedPiece[i] = host_in_sp[i];
                    MG_RowSolved[i] = host_solved[i];
                    MG_RhsSolved[i] = host_solved[i] ? MG_Rows[i].rhs : 0.0;
                }
            }
            MG_DeviceBytesRequested = 0;
            MGd_solved = mg_device_alloc<char>((size_t)n_gas, "mg_row_solved");
            MGd_in_solved_piece = mg_device_alloc<char>((size_t)n_gas, "mg_row_in_solved");
            MGd_diag = mg_device_alloc<double>((size_t)n_gas, "mg_row_diag");
            MGd_anchor = mg_device_alloc<long long>((size_t)n_gas, "mg_row_anchor");
            MGd_piece = mg_device_alloc<long long>((size_t)n_gas, "mg_row_piece");
#if defined(MG_HYPRE_ON_DEVICE)
            MGd_rhs_solved = mg_device_alloc<HYPRE_Real>((size_t)n_gas, "mg_row_rhs_solved");
#endif
            int alloc_fail = MG_DeviceAllocFailed;
            MPI_Allreduce(MPI_IN_PLACE, &alloc_fail, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            MG_DeviceAllocFailed = 0;
            if(alloc_fail) {
                stop_code = 8805;
            } else if(n_gas > 0) {
                gizmo_gpu_copy_to_device(MGd_solved, host_solved.data(), (size_t)n_gas * sizeof(char));
                gizmo_gpu_copy_to_device(MGd_in_solved_piece, host_in_sp.data(), (size_t)n_gas * sizeof(char));
                gizmo_gpu_copy_to_device(MGd_diag, host_diag.data(), (size_t)n_gas * sizeof(double));
                gizmo_gpu_copy_to_device(MGd_anchor, host_anchor.data(), (size_t)n_gas * sizeof(long long));
                gizmo_gpu_copy_to_device(MGd_piece, host_piece.data(), (size_t)n_gas * sizeof(long long));
#if defined(MG_HYPRE_ON_DEVICE)
                gizmo_gpu_copy_to_device(MGd_rhs_solved, host_rhs_solved.data(), (size_t)n_gas * sizeof(HYPRE_Real));
#endif
            }
        }

        if(!stop_code) {
            MPI_Allreduce(&floor_loc, &n_floor_pieces, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(&imbalance_loc, &worst_imbalance, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            MPI_Allreduce(&nonfinite_loc, &nonfinite_coeff, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            if(nonfinite_coeff > 0) {
                if(ThisTask == 0) {PRINT_WARNING("MG matrix or right-hand side has %lld non-finite rows", nonfinite_coeff);}
                stop_code = 8803;
            } else if(worst_imbalance > MG_RHS_IMBALANCE_STRUCTURAL) {
                if(ThisTask == 0) {PRINT_WARNING("MG right-hand side does not sum to roundoff on a connected piece (|sum b|/sum s = %g): the face fluxes are not antisymmetric", worst_imbalance);}
                stop_code = 8802;
            } else if(worst_imbalance > MG_CG_TOL && ThisTask == 0) {
                PRINT_WARNING("MG right-hand side sums to |sum b|/sum s = %g on a connected piece, above the solve tolerance %g: that piece cannot converge below it", worst_imbalance, MG_CG_TOL);
            }
        }
    }

    int iterations = 0;
    const char *outcome = "converged";
    double rel_resid = 0;
    struct mg_solve_metrics metrics = {0, 0, 0, 0, 0, 0, 0, 0};
    int redone_on_fresh_hierarchy = 0;
    MG_LastSolveReusedAMG = 0;

    double *d_x = NULL, *d_env = NULL;
    if(!stop_code) {
        MG_DeviceBytesRequested = 0;
        d_x = mg_device_alloc<double>((size_t)n_gas, "mg_solution_x");
        d_env = mg_device_alloc<double>((size_t)n_gas, "mg_solution_env");
        int x_fail = MG_DeviceAllocFailed;
        MPI_Allreduce(MPI_IN_PLACE, &x_fail, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        MG_DeviceAllocFailed = 0;
        if(x_fail) {
            if(ThisTask == 0) {PRINT_WARNING("MG: device memory for the solution/envelope could not be allocated on some task (task 0 asked for %g MB)", MG_DeviceBytesRequested / (1024. * 1024.));}
            stop_code = 8806;
        }
    }
#ifndef MG_HYPRE_ON_DEVICE
    std::vector<double> x_host((size_t)DMAX(n_gas, 1), 0.0);
#endif

    for(int attempt = 0; attempt < 2; attempt++) {
        int redo = 0;
        if(!stop_code) {
#if defined(MHD_MODIFIED_GRADIENT_CG_ONLY) || defined(MHD_MODIFIED_GRADIENT_USE_PARDISO)
            iterations = mg_solve_backend(x_host.data());
#elif defined(MG_HYPRE_ON_DEVICE)
            iterations = mg_solve_backend(NULL, d_x);
#else
            iterations = mg_solve_backend(x_host.data(), NULL);
#endif
            if(iterations < 0) {stop_code = 8806;}   /* the backend could not allocate its system (same on every task) */
        }
        if(!stop_code) {
            int nonfinite_loc = 0, nonfinite = 0;
#ifdef MG_HYPRE_ON_DEVICE
            if(n_gas > 0) {
                const char *d_sol = MGd_solved;
                Kokkos::parallel_reduce("mg_mask_and_check_x", Kokkos::RangePolicy<>(0, n_gas),
                    KOKKOS_LAMBDA(const int i, int &nf) {
                        if(!d_sol[i]) {d_x[i] = 0.0;}
                        else if(!isfinite(d_x[i])) {nf |= 1;}
                    }, Kokkos::BOr<int>(nonfinite_loc));
            }
#else
            for(int i = 0; i < n_gas; i++) {if(!isfinite(x_host[i])) {nonfinite_loc = 1;}}
            if(!nonfinite_loc && n_gas > 0) {
                gizmo_gpu_copy_to_device(d_x, x_host.data(), (size_t)n_gas * sizeof(double));
            }
#endif
            MPI_Allreduce(&nonfinite_loc, &nonfinite, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            if(nonfinite && MG_LastSolveReusedAMG && attempt == 0) {redo = 1;}   /* redone on a fresh hierarchy below */
            else if(nonfinite) {
                if(ThisTask == 0) {PRINT_WARNING("MG solve returned a non-finite solution");}
                stop_code = 8803;
            }
        }
        if(!redo && !stop_code && !mg_residual_and_judge_device(d_x, d_env, &metrics)) {
            if(ThisTask == 0) {PRINT_WARNING("MG: device memory for the residual check could not be allocated on some task (task 0 asked for %g MB)", MG_DeviceBytesRequested / (1024. * 1024.));}
            stop_code = 8806;
        }
        if(!redo && !stop_code) {
            rel_resid = metrics.G;
        }
#ifdef MG_KEEP_AMG_HIERARCHY
        /* metrics.G is the same on every task, so these decisions are too: a fresh hierarchy is kept only if its solve met the
           tolerance, and a solve on a kept one that missed it (or came back non-finite) is redone once on a fresh one before
           anything is applied */
        int judged = !redo && !stop_code && (metrics.n_unexplained == 0);
        if(judged && !MG_LastSolveReusedAMG && !(metrics.G <= MG_CG_TOL)) {mg_release_kept_amg_hierarchy();}
        if(judged && MG_LastSolveReusedAMG && attempt == 0 && !(metrics.G <= MG_CG_TOL)) {redo = 1;}
        if(!redo) {break;}
        mg_release_kept_amg_hierarchy(); redone_on_fresh_hierarchy = 1;
#else
        break;
#endif
    }
    if(!stop_code) {
        if(metrics.n_unexplained > 0) {
            if(ThisTask == 0) {PRINT_WARNING("MG solve left a residual on %lld rows that carry neither field nor correction flux", metrics.n_unexplained);}
            endrun(8803);
            outcome = "stopped";
        } else {
            bool converged = (metrics.G <= MG_CG_TOL);
            /* applied only if it lowers the divergence globally, in the field-scaled norm, and in its worst row */
            bool improves = !metrics.any_rows || ((metrics.G < 1) && (metrics.P < metrics.P0) && (metrics.M <= metrics.M0));
            if(!improves) {
                /* keep the last accepted coefficients and pieces; mark Flag_SkipMGSolve = 2 so hydro reuses
                   the previous MG correction (Flag_SkipMGSolve != 0) while mhd_B_face_limiter_mode keeps mode 1
                   because the gradients pass ran without its CG correction */
                outcome = converged ? "converged globally but raises the worst row; previous MG correction kept, no CG correction this step"
                                    : "not converged; previous MG correction kept, no CG correction this step";
                All.Flag_SkipMGSolve = 2;
                GIZMO_GPU_ENSURE_ALL_FRESH();
            } else if(!converged) {outcome = "not converged; applied (lowers the divergence)";}
            if((!converged || !improves) && ThisTask == 0) {
                PRINT_WARNING("MG solve %s after %d iterations: |r|/|b| %g (tolerance %g), sqrt(sum r^2/sum s^2) %g -> %g, max |r|/d %g -> %g",
                              outcome, iterations, metrics.G, MG_CG_TOL, metrics.P0, metrics.P, metrics.M0, metrics.M);
            }
            if(improves) {mg_commit_solution_device(d_x, d_env);}
#ifdef DIVBCLEANING_DEDNER
            if(converged && improves) {   /* the face divergence is now zero, so the cleaning potential it sourced is spurious */
                bool phi_reset_gpu = false;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
                if(dev_pipe && N_gas > 0) {
                    using namespace particle_arena;
                    auto phase = device_begin(fields(FG_GEOM), fields(FG_HYDRO_PRIM) | fields(FG_HYDRO_ACCUM), "mg_reset_dedner_phi");
                    const struct particle_data *P_d = phase.p; struct gas_cell_data *C_d = phase.cell;
                    Kokkos::parallel_for("mg_reset_dedner_phi", Kokkos::RangePolicy<>(0, N_gas), KOKKOS_LAMBDA(const int i) {
                        if(P_d[i].Type == 0) {C_d[i].Phi = C_d[i].PhiPred = C_d[i].DtPhi = 0;}
                    });
                    device_end(phase);
                    Kokkos::fence("mg_reset_dedner_phi_fence");
                    phi_reset_gpu = true;
                }
#endif
                if(!phi_reset_gpu) {
                    particle_arena::layout_drain("mg_reset_dedner_phi_host");
                    for(int i = 0; i < N_gas; i++) {if(P[i].Type == 0) {CellP[i].Phi = CellP[i].PhiPred = CellP[i].DtPhi = 0;}}
                    gpu_particles_arena_invalidate();
                }
            }
#endif
        }
    } else {
        endrun(stop_code);
        outcome = "stopped";
    }
    if(ThisTask == 0) {
        PRINT_STATUS(" ..MG solve: %lld connected pieces (%lld below the noise floor), %lld cross-task piece links (%s, cc_rounds=%d), %d iterations%s, |r|/|b| = %g, %s",
                     pieces.pieces, n_floor_pieces, pieces.cross_task_links, pieces.replicated ? "gathered" : "labels propagated", pieces.cc_rounds,
                     iterations, MG_LastSolveReusedAMG ? " (kept AMG hierarchy)" : (redone_on_fresh_hierarchy ? " (redone on a fresh AMG hierarchy)" : ""), rel_resid, outcome);
        if(!All.Flag_SkipMGSolve && !stop_code && (metrics.n_unexplained == 0)) {
            PRINT_STATUS(" ..MG residuals (uncorrected -> applied): sqrt(sum r^2/sum s^2) %g -> %g, max |r|/d %g -> %g; correction flux / field flux %g",
                         metrics.P0, metrics.P, metrics.M0, metrics.M, metrics.C);
        } else if(!stop_code) {
            PRINT_STATUS(" ..MG residuals (uncorrected): sqrt(sum r^2/sum s^2) %g -> %g; the kept MG correction is not re-evaluated on this graph",
                         metrics.P0, metrics.M0);
        }
        if(!pieces.replicated) {PRINT_STATUS(" ..MG piece labels propagated in %d rounds", pieces.rounds);}
    }

    Kokkos::fence("mg_solve_teardown");
    mg_device_free_unfenced(d_x); mg_device_free_unfenced(d_env);
    mg_cleanup_exchange();
    mg_free_graph();
    free(MG_Rows); MG_Rows = NULL;
    MG_RowSolved.clear(); MG_RhsSolved.clear(); MG_RowInSolvedPiece.clear();
    if(ThisTask == 0) PRINT_STATUS(" ..MG correction complete.");
}

#endif /* MHD_MODIFIED_GRADIENT */
