/* Copyright (c) 2026 Ulrich Steinwandel
 * Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hdf5.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "resolvedism_stellar_tables.h"
#include "resolvedism_wind_lookup.h"

#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES

struct StellarTables StellarTbl;
static void stbl_build_death_fractions(void);

/* ========================================================================
 *  Index computation: binary search for non-uniform grids (M, Z),
 *  direct O(1) formula for the uniform age grid.
 * ======================================================================== */

/* Binary search: find i0 such that grid[i0] <= val < grid[i0+1], with
 * fractional position f in [0,1].  Clamps to grid boundaries. */
static inline void stbl_idx_bsearch(const double *grid, int N, double val, int *i0, double *f)
{
    if(val <= grid[0])   { *i0 = 0;     *f = 0.0; return; }
    if(val >= grid[N-1]) { *i0 = N - 2; *f = 1.0; return; }
    int lo = 0, hi = N - 1;
    while(hi - lo > 1) { int mid = (lo + hi) / 2; if(grid[mid] <= val) lo = mid; else hi = mid; }
    *i0 = lo;
    *f  = (val - grid[lo]) / (grid[hi] - grid[lo]);
}

static inline void stbl_idx_Z(double logZ, int *i0, double *f)
{
    stbl_idx_bsearch(StellarTbl.log_Z, STBL_NZ, logZ, i0, f);
}

static inline void stbl_idx_M(double logM, int *i0, double *f)
{
    stbl_idx_bsearch(StellarTbl.log_M, STBL_NM, logM, i0, f);
}

static inline void stbl_idx_age(double log_age, int *i0, double *f)
{
    /* Age grid is non-uniform (adaptive) — use binary search */
    stbl_idx_bsearch(StellarTbl.log_age, STBL_NAGE, log_age, i0, f);
}

/* flat index helpers */
#define IDX2(iz,im)       ((iz) * STBL_NM + (im))
#define IDX3(iz,im,ia)    (((iz) * STBL_NM + (im)) * STBL_NAGE + (ia))
#define IDX4(iz,im,ia,ie) ((((iz) * STBL_NM + (im)) * STBL_NAGE + (ia)) * STBL_NELEM + (ie))

/* ========================================================================
 *  Bilinear interpolation on 2D [NZ x NM] arrays (stored flat)
 * ======================================================================== */
static inline double interp2d(const double *arr, double logM, double logZ)
{
    int iz, im; double fz, fm;
    stbl_idx_Z(logZ, &iz, &fz);
    stbl_idx_M(logM, &im, &fm);
    double v00 = arr[IDX2(iz,   im  )];
    double v01 = arr[IDX2(iz,   im+1)];
    double v10 = arr[IDX2(iz+1, im  )];
    double v11 = arr[IDX2(iz+1, im+1)];
    return (1-fz)*(1-fm)*v00 + (1-fz)*fm*v01 + fz*(1-fm)*v10 + fz*fm*v11;
}

/* Boundary-aware bilinear: if the four corners of the (logM, logZ) cell share
 * the same remnant_type, do standard bilinear. Otherwise the cell straddles a
 * rem_type discontinuity (e.g. WD↔ECSN around 7-8 Msun), and the underlying
 * physics is discontinuous — fall back to the nearest corner (same selection
 * stellar_remnant_type uses). This guarantees that any quantity whose meaning
 * is rem_type-conditional (M_preSN, rem_mass, per-element ejecta) stays
 * self-consistent with the chosen rem_type, preserving the closure invariant
 * M_preSN − rem − Σ ej = 0 at every interpolation point. */
static inline double interp2d_rt_aware(const double *arr, double logM, double logZ)
{
    int iz, im; double fz, fm;
    stbl_idx_Z(logZ, &iz, &fz);
    stbl_idx_M(logM, &im, &fm);
    int rt00 = StellarTbl.remnant_type[IDX2(iz,   im  )];
    int rt01 = StellarTbl.remnant_type[IDX2(iz,   im+1)];
    int rt10 = StellarTbl.remnant_type[IDX2(iz+1, im  )];
    int rt11 = StellarTbl.remnant_type[IDX2(iz+1, im+1)];
    if(rt00 == rt01 && rt00 == rt10 && rt00 == rt11) {
        double v00 = arr[IDX2(iz,   im  )];
        double v01 = arr[IDX2(iz,   im+1)];
        double v10 = arr[IDX2(iz+1, im  )];
        double v11 = arr[IDX2(iz+1, im+1)];
        return (1-fz)*(1-fm)*v00 + (1-fz)*fm*v01 + fz*(1-fm)*v10 + fz*fm*v11;
    }
    int iz_near = (fz > 0.5) ? iz + 1 : iz;
    int im_near = (fm > 0.5) ? im + 1 : im;
    return arr[IDX2(iz_near, im_near)];
}

/* Boundary-aware variant for per-element ejecta arrays (extra elem stride). */
static inline double interp2d_elem_rt_aware(const double *arr, double logM, double logZ, int elem)
{
    int iz, im; double fz, fm;
    stbl_idx_Z(logZ, &iz, &fz);
    stbl_idx_M(logM, &im, &fm);
    int rt00 = StellarTbl.remnant_type[IDX2(iz,   im  )];
    int rt01 = StellarTbl.remnant_type[IDX2(iz,   im+1)];
    int rt10 = StellarTbl.remnant_type[IDX2(iz+1, im  )];
    int rt11 = StellarTbl.remnant_type[IDX2(iz+1, im+1)];
    int b00 = (IDX2(iz,   im  )) * STBL_NELEM + elem;
    int b01 = (IDX2(iz,   im+1)) * STBL_NELEM + elem;
    int b10 = (IDX2(iz+1, im  )) * STBL_NELEM + elem;
    int b11 = (IDX2(iz+1, im+1)) * STBL_NELEM + elem;
    if(rt00 == rt01 && rt00 == rt10 && rt00 == rt11) {
        return (1-fz)*(1-fm)*arr[b00] + (1-fz)*fm*arr[b01]
             + fz*(1-fm)*arr[b10]     + fz*fm*arr[b11];
    }
    int iz_near = (fz > 0.5) ? iz + 1 : iz;
    int im_near = (fm > 0.5) ? im + 1 : im;
    return arr[(IDX2(iz_near, im_near)) * STBL_NELEM + elem];
}

/* ========================================================================
 *  Trilinear interpolation on 3D [NZ x NM x NAGE] float arrays
 * ======================================================================== */
static inline double interp3d(const float *arr, double logM, double logZ, double log_age)
{
    int iz, im, ia; double fz, fm, fa;
    stbl_idx_Z(logZ, &iz, &fz);
    stbl_idx_M(logM, &im, &fm);
    stbl_idx_age(log_age, &ia, &fa);

    /* Trilinear interpolation with DEAD-NODE (-99 sentinel) exclusion
     * (2026-07-04): the log-luminosity tables flag dead/no-emission nodes
     * with -99, and naive blending lets a single dead stencil corner crater
     * the result: 0.974*37.9 + 0.026*(-99) = 34.3 -> a young 20 Msun star's
     * L_ion came out 4400x low -> no HII region in the M1 run (caught by
     * RTDBG traces on sn20_rmhd).  Exclude corners < -90 and renormalize by
     * the surviving weight; only if ALL corners are dead return -99 (a truly
     * dead star).  Non-log tables (yields, remnant masses -- >= 0 everywhere)
     * never contain the sentinel, so their interpolation is unchanged. */
    const double v[8] = {
        arr[IDX3(iz,   im,   ia  )], arr[IDX3(iz,   im,   ia+1)],
        arr[IDX3(iz,   im+1, ia  )], arr[IDX3(iz,   im+1, ia+1)],
        arr[IDX3(iz+1, im,   ia  )], arr[IDX3(iz+1, im,   ia+1)],
        arr[IDX3(iz+1, im+1, ia  )], arr[IDX3(iz+1, im+1, ia+1)] };
    const double w[8] = {
        (1-fz)*(1-fm)*(1-fa), (1-fz)*(1-fm)*fa,
        (1-fz)*fm*(1-fa),     (1-fz)*fm*fa,
        fz*(1-fm)*(1-fa),     fz*(1-fm)*fa,
        fz*fm*(1-fa),         fz*fm*fa };
    double vsum = 0, wsum = 0; int k;
    for(k = 0; k < 8; k++) { if(v[k] > -90.0) { vsum += w[k]*v[k]; wsum += w[k]; } }
    if(wsum <= 0) return -99.0;   /* every corner dead -> dead star */
    return vsum / wsum;
}

#ifdef GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP
/* STL-391/392/411: each grid star of the (M, Z) cell is read at the same fraction of its own lifetime as the star,
 * age_c = age t_life,c / t_life(M, Z) with t_life the interpolated lifetime that sets the star's death */
static inline double stbl_corner_log_age(double log_age, double log_lt_star, int iz, int im)
{
    double lt_c = StellarTbl.lifetime_yr[IDX2(iz, im)];
    if(!(lt_c > 0) || !isfinite(log_lt_star)) return log_age;
    return log_age + (log10(lt_c) - log_lt_star);
}
static inline double stbl_log_lifetime(double logM, double logZ)
{
    double lt = stellar_lifetime(logM, logZ);
    return (lt > 0) ? log10(lt) : NAN;
}
/* trilinear as interp3d, each (Z, M) corner at its own phase-matched age; nodes with v <= dead_at are dead (log tables:
 * -90, the -99 sentinel; v_wind: 0, the value after a track's death) and dropped with their weight; all dead: dead_value */
static inline double interp3d_phase(const float *arr, double logM, double logZ, double log_age, double dead_at, double dead_value)
{
    int iz, im; double fz, fm;
    stbl_idx_Z(logZ, &iz, &fz);
    stbl_idx_M(logM, &im, &fm);
    double log_lt = stbl_log_lifetime(logM, logZ), vsum = 0, wsum = 0;
    for(int c = 0; c < 4; c++) {
        int jz = iz + (c >> 1), jm = im + (c & 1), ia; double fa;
        double wzm = ((c >> 1) ? fz : 1 - fz) * ((c & 1) ? fm : 1 - fm);
        stbl_idx_age(stbl_corner_log_age(log_age, log_lt, jz, jm), &ia, &fa);
        double v0 = arr[IDX3(jz, jm, ia)], v1 = arr[IDX3(jz, jm, ia+1)];
        if(v0 > dead_at) {vsum += wzm * (1-fa) * v0; wsum += wzm * (1-fa);}
        if(v1 > dead_at) {vsum += wzm * fa * v1; wsum += wzm * fa;}
    }
    if(wsum <= 0) return dead_value;
    return vsum / wsum;
}
#define STBL_INTERP3D_LOG(arr, logM, logZ, log_age) interp3d_phase(arr, logM, logZ, log_age, -90.0, -99.0)
#else
#define STBL_INTERP3D_LOG(arr, logM, logZ, log_age) interp3d(arr, logM, logZ, log_age)
#endif

/* ========================================================================
 *  HDF5 helper: read a dataset into a pre-allocated buffer
 * ======================================================================== */
/* abort unless the dataset holds exactly n elements (table grid must match STBL_* dimensions) */
static void check_hdf5_extent(hid_t ds, const char *name, size_t n)
{
    hid_t sp = H5Dget_space(ds);
    hssize_t npts = H5Sget_simple_extent_npoints(sp);
    H5Sclose(sp);
    if(npts < 0 || (size_t)npts != n) { printf("ERROR: stellar table dataset '%s' has %lld elements, expected %zu (table grid does not match STBL_* in resolvedism_stellar_tables.h)\n", name, (long long)npts, n); endrun(1); }
}

static void read_hdf5_dataset_double(hid_t file, const char *name, double *buf, size_t n)
{
    hid_t ds = H5Dopen(file, name);
    if(ds < 0) { printf("ERROR: cannot open HDF5 dataset '%s'\n", name); endrun(1); }
    check_hdf5_extent(ds, name, n);
    if(H5Dread(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) < 0) { printf("ERROR: H5Dread failed for '%s'\n", name); endrun(1); }
    H5Dclose(ds);
}

/* Read double dataset into a float buffer (downcast to save memory) */
static void read_hdf5_dataset_as_float(hid_t file, const char *name, float *buf, size_t n)
{
    double *tmp = (double *)malloc(n * sizeof(double));
    if(!tmp) { printf("ERROR: malloc failed for dataset '%s' (%zu doubles)\n", name, n); endrun(1); }
    read_hdf5_dataset_double(file, name, tmp, n);
    for(size_t i = 0; i < n; i++) buf[i] = (float)tmp[i];
    free(tmp);
}

static void read_hdf5_dataset_int(hid_t file, const char *name, int *buf, size_t n)
{
    /* remnant_type is stored as int64 in HDF5, read via native long then cast */
    long *tmp = (long *)malloc(n * sizeof(long));
    if(!tmp) { printf("ERROR: malloc failed for dataset '%s'\n", name); endrun(1); }
    hid_t ds = H5Dopen(file, name);
    if(ds < 0) { printf("ERROR: cannot open HDF5 dataset '%s'\n", name); endrun(1); }
    check_hdf5_extent(ds, name, n);
    if(H5Dread(ds, H5T_NATIVE_LONG, H5S_ALL, H5S_ALL, H5P_DEFAULT, tmp) < 0) { printf("ERROR: H5Dread failed for '%s'\n", name); endrun(1); }
    H5Dclose(ds);
    for(size_t i = 0; i < n; i++) buf[i] = (int)tmp[i];
    free(tmp);
}

/* ========================================================================
 *  Load the unified stellar tables from HDF5
 * ======================================================================== */
void resolvedism_load_stellar_tables(void)
{
    if(ThisTask == 0) printf("RESOLVEDISM TABLES: loading stellar tables from %s\n", All.StellarTablesFile);

    size_t n3d = (size_t)STBL_NZ * STBL_NM * STBL_NAGE;

    /* Allocate 3D arrays (float to save memory: ~33 MB each, ~230 MB total for 7 arrays) */
    StellarTbl.M_current       = (float *)mymalloc("stbl_Mcur",    n3d * sizeof(float));
    StellarTbl.v_wind          = (float *)mymalloc("stbl_vwind",   n3d * sizeof(float));
    StellarTbl.log_Q_ion       = (float *)mymalloc("stbl_logQion", n3d * sizeof(float));
    StellarTbl.log_L_FUV       = (float *)mymalloc("stbl_logLFUV", n3d * sizeof(float));
    StellarTbl.log_L_LW        = (float *)mymalloc("stbl_logLLW",  n3d * sizeof(float));
    StellarTbl.log_L_FUV_total = (float *)mymalloc("stbl_logLFUVt",n3d * sizeof(float));
    StellarTbl.log_L_bol       = (float *)mymalloc("stbl_logLbol", n3d * sizeof(float));
    StellarTbl.logR_cm         = (float *)mymalloc("stbl_logRcm",  n3d * sizeof(float));

    /* Non-ionizing band luminosities — always needed for G0_VARIABLE / tree-based fluxes */
    StellarTbl.log_L_NUV       = (float *)mymalloc("stbl_logLNUV",    n3d * sizeof(float));
    StellarTbl.log_L_NUV_lo    = (float *)mymalloc("stbl_logLNUVlo",  n3d * sizeof(float));
    StellarTbl.log_L_FUV_M1    = (float *)mymalloc("stbl_logLFUVM1",  n3d * sizeof(float));
    StellarTbl.log_L_OPT_NIR   = (float *)mymalloc("stbl_logLOPT",    n3d * sizeof(float));

    /* Ionizing sub-band luminosities for M1 RT */
#if defined(RADTRANSFER) || defined(TREE_RAY_PI) /* TREE_RAY_PI: per-step <hnu>_ion reads log_L_ion_tot */
    StellarTbl.log_L_ion_tot   = (float *)mymalloc("stbl_logLiont", n3d * sizeof(float));
    StellarTbl.log_L_ion_H0    = (float *)mymalloc("stbl_logLiH0",  n3d * sizeof(float));
    StellarTbl.log_L_ion_He0   = (float *)mymalloc("stbl_logLiHe0", n3d * sizeof(float));
    StellarTbl.log_L_ion_He1   = (float *)mymalloc("stbl_logLiHe1", n3d * sizeof(float));
    StellarTbl.log_L_ion_He2   = (float *)mymalloc("stbl_logLiHe2", n3d * sizeof(float));
#else
    StellarTbl.log_L_ion_tot = StellarTbl.log_L_ion_H0 = StellarTbl.log_L_ion_He0 = NULL;
    StellarTbl.log_L_ion_He1 = StellarTbl.log_L_ion_He2 = NULL;
#endif

    /* Cumulative wind ejecta is always loaded (used by SN injection when WINDS is off
     * to add the wind mass that would otherwise have been injected during the star's life).
     * Surface abundances only if WINDS enabled (used for wind-on diagnostics). */
    size_t n4d = n3d * STBL_NELEM;
    StellarTbl.surface_abundances = NULL;
    StellarTbl.elem_ej_wind_cumulative = (float *)mymalloc("stbl_wcum",  n4d * sizeof(float));
#ifdef GALSF_RESOLVEDISM_WINDS
    StellarTbl.surface_abundances = (float *)mymalloc("stbl_surfab", n4d * sizeof(float));
#endif

    /* Rank 0 reads HDF5, then broadcasts */
    if(ThisTask == 0)
    {
        hid_t file = H5Fopen(All.StellarTablesFile, H5F_ACC_RDONLY, H5P_DEFAULT);
        if(file < 0) { printf("ERROR: cannot open stellar tables file '%s'\n", All.StellarTablesFile); endrun(1); }

        /* 1D grid axes */
        read_hdf5_dataset_double(file, "log_Z",      StellarTbl.log_Z,   STBL_NZ);
        read_hdf5_dataset_double(file, "Z",           StellarTbl.Z,       STBL_NZ);
        read_hdf5_dataset_double(file, "log_M_init",  StellarTbl.log_M,   STBL_NM);
        double M_tmp[STBL_NM];
        read_hdf5_dataset_double(file, "M_init",      M_tmp,              STBL_NM);
        for(int i = 0; i < STBL_NM; i++) StellarTbl.M[i] = M_tmp[i];
        read_hdf5_dataset_double(file, "log_age_yr",  StellarTbl.log_age, STBL_NAGE);

        /* 2D scalar datasets [NZ x NM] */
        size_t n2d = (size_t)STBL_NZ * STBL_NM;
        read_hdf5_dataset_double(file, "lifetime_yr",  StellarTbl.lifetime_yr,  n2d);
        read_hdf5_dataset_double(file, "remnant_mass", StellarTbl.remnant_mass, n2d);
        read_hdf5_dataset_int   (file, "remnant_type", StellarTbl.remnant_type, n2d);
        read_hdf5_dataset_double(file, "M_preSN",      StellarTbl.M_preSN,     n2d);
        read_hdf5_dataset_double(file, "M_CO_core",    StellarTbl.M_CO_core,   n2d);
        read_hdf5_dataset_double(file, "M_He_core",    StellarTbl.M_He_core,   n2d);

        /* PMS duration (feedback delay) [NZ x NM] */
        read_hdf5_dataset_double(file, "t_PMS", StellarTbl.t_PMS, n2d);

        /* Phase transition times [NZ x NM], in years — zero means phase not reached */
        read_hdf5_dataset_double(file, "phase_transitions/t_MS_start",      StellarTbl.t_MS_start,      n2d);
        read_hdf5_dataset_double(file, "phase_transitions/t_MS_end",        StellarTbl.t_MS_end,        n2d);
        read_hdf5_dataset_double(file, "phase_transitions/t_RGB_start",     StellarTbl.t_RGB_start,     n2d);
        read_hdf5_dataset_double(file, "phase_transitions/t_CHeB_start",    StellarTbl.t_CHeB_start,    n2d);
        read_hdf5_dataset_double(file, "phase_transitions/t_AGB_start",     StellarTbl.t_AGB_start,     n2d);
        read_hdf5_dataset_double(file, "phase_transitions/t_AGB_end",       StellarTbl.t_AGB_end,       n2d);
        read_hdf5_dataset_double(file, "phase_transitions/t_postAGB_start", StellarTbl.t_postAGB_start, n2d);
        read_hdf5_dataset_double(file, "phase_transitions/t_WR_start",      StellarTbl.t_WR_start,      n2d);

        /* 3D time-dependent datasets */
        read_hdf5_dataset_as_float(file, "M_current",      StellarTbl.M_current,       n3d);
        read_hdf5_dataset_as_float(file, "v_wind",         StellarTbl.v_wind,          n3d);
        read_hdf5_dataset_as_float(file, "log_Q_ion",      StellarTbl.log_Q_ion,       n3d);
        read_hdf5_dataset_as_float(file, "log_L_FUV",      StellarTbl.log_L_FUV,       n3d);
        read_hdf5_dataset_as_float(file, "log_L_LW",       StellarTbl.log_L_LW,        n3d);
        read_hdf5_dataset_as_float(file, "log_L_FUV_total",StellarTbl.log_L_FUV_total, n3d);
        read_hdf5_dataset_as_float(file, "log_L_bol",      StellarTbl.log_L_bol,       n3d);
        read_hdf5_dataset_as_float(file, "logR_cm",         StellarTbl.logR_cm,         n3d);

        /* Non-ionizing band luminosities — always needed */
        read_hdf5_dataset_as_float(file, "log_L_NUV",      StellarTbl.log_L_NUV,       n3d);
        read_hdf5_dataset_as_float(file, "log_L_NUV_lo",   StellarTbl.log_L_NUV_lo,    n3d);
        read_hdf5_dataset_as_float(file, "log_L_FUV_M1",   StellarTbl.log_L_FUV_M1,    n3d);
        read_hdf5_dataset_as_float(file, "log_L_OPT_NIR",  StellarTbl.log_L_OPT_NIR,   n3d);

        /* Ionizing sub-band luminosities (only for M1 RT) */
#if defined(RADTRANSFER) || defined(TREE_RAY_PI)
        read_hdf5_dataset_as_float(file, "log_L_ion_tot",  StellarTbl.log_L_ion_tot,   n3d);
        read_hdf5_dataset_as_float(file, "log_L_ion_H0",   StellarTbl.log_L_ion_H0,    n3d);
#if (RT_CHEM_PHOTOION >= 2)
        read_hdf5_dataset_as_float(file, "log_L_ion_He0",  StellarTbl.log_L_ion_He0,   n3d);
        read_hdf5_dataset_as_float(file, "log_L_ion_He1",  StellarTbl.log_L_ion_He1,   n3d);
        read_hdf5_dataset_as_float(file, "log_L_ion_He2",  StellarTbl.log_L_ion_He2,   n3d);
#endif
#endif

        /* Cumulative wind ejecta — lives in a sibling file (split for size).
         * Same directory as the unified table. */
        {
            char wind_path[512];
            strncpy(wind_path, All.StellarTablesFile, sizeof(wind_path) - 1);
            wind_path[sizeof(wind_path) - 1] = 0;
            char *slash = strrchr(wind_path, '/');
            char *name = slash ? slash + 1 : wind_path;
            if(strlen(name) + strlen("stellar_wind_cumulative.hdf5") >= sizeof(wind_path) - (size_t)(name - wind_path)) {
                printf("ERROR: StellarTablesFile path '%s' too long\n", All.StellarTablesFile);
                endrun(1);
            }
            strcpy(name, "stellar_wind_cumulative.hdf5");
            hid_t wf = H5Fopen(wind_path, H5F_ACC_RDONLY, H5P_DEFAULT);
            if(wf < 0) { printf("ERROR: cannot open '%s'\n", wind_path); endrun(1); }
            read_hdf5_dataset_as_float(wf, "elem_ej_wind_cumulative", StellarTbl.elem_ej_wind_cumulative, n3d * STBL_NELEM);
            if(H5Lexists(wf, "elem_ej_wind_total", H5P_DEFAULT) <= 0) {   /* tables before the late-wind release */
                printf("ERROR: '%s' has no elem_ej_wind_total: stella-tables older than this reader\n", wind_path); endrun(1);
            }
            read_hdf5_dataset_double(wf, "elem_ej_wind_total", StellarTbl.elem_ej_wind_total, (size_t)STBL_NZ * STBL_NM * STBL_NELEM);
            H5Fclose(wf);
            printf("RESOLVEDISM TABLES: loaded elem_ej_wind_cumulative from %s\n", wind_path);
        }
#ifdef GALSF_RESOLVEDISM_WINDS
        read_hdf5_dataset_as_float(file, "surface_abundances",     StellarTbl.surface_abundances,     n3d * STBL_NELEM);
#endif

        /* Absolute element ejecta tables (X_init baked in by table builder) */
        read_hdf5_dataset_double(file, "elem_ej_SN_mass",  StellarTbl.elem_ej_SN_mass,  (size_t)STBL_NZ * STBL_NM * STBL_NELEM);
        read_hdf5_dataset_double(file, "elem_ej_AGB_mass", StellarTbl.elem_ej_AGB_mass, (size_t)STBL_NZ * STBL_NM * STBL_NELEM);
        read_hdf5_dataset_double(file, "X_init",           StellarTbl.X_init,           (size_t)STBL_NZ * STBL_NELEM);

        /* Type Ia yields per Z [NZ * NELEM] (a single [NELEM] vector is an older table: refused by the extent check) */
#ifdef GALSF_RESOLVEDISM_TYPE_IA
        read_hdf5_dataset_double(file, "type_ia_yields", StellarTbl.type_ia_yields, (size_t)STBL_NZ * STBL_NELEM);
#else
        memset(StellarTbl.type_ia_yields, 0, sizeof(StellarTbl.type_ia_yields));
#endif

        H5Fclose(file);
    }

    /* Broadcast everything from rank 0 */
    MPI_Bcast(StellarTbl.log_Z,   STBL_NZ,   MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.Z,       STBL_NZ,   MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.log_M,   STBL_NM,   MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.M,       STBL_NM,   MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.log_age, STBL_NAGE,  MPI_DOUBLE, 0, MPI_COMM_WORLD);

    size_t n2d = (size_t)STBL_NZ * STBL_NM;
    MPI_Bcast(StellarTbl.lifetime_yr,  n2d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.remnant_mass, n2d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.remnant_type, n2d, MPI_INT,    0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.M_preSN,     n2d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.M_CO_core,   n2d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.M_He_core,   n2d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.t_PMS,            n2d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.t_MS_start,      n2d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.t_MS_end,        n2d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.t_RGB_start,     n2d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.t_CHeB_start,    n2d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.t_AGB_start,     n2d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.t_AGB_end,       n2d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.t_postAGB_start, n2d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.t_WR_start,      n2d, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Bcast(StellarTbl.M_current,       n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.v_wind,          n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.log_Q_ion,       n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.log_L_FUV,       n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.log_L_LW,        n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.log_L_FUV_total, n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.log_L_bol,       n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.logR_cm,         n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);

    MPI_Bcast(StellarTbl.log_L_NUV,       n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.log_L_NUV_lo,    n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.log_L_FUV_M1,    n3d, MPI_FLOAT, 0, MPI_COMM_WORLD); /* 2026-07-04: was MISSING from bcast -> non-root ranks read 0 -> M1 FUV field (G0) dead on any star not on rank 0 */
    MPI_Bcast(StellarTbl.log_L_OPT_NIR,   n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);

#if defined(RADTRANSFER) || defined(TREE_RAY_PI)
    MPI_Bcast(StellarTbl.log_L_ion_tot,   n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.log_L_ion_H0,    n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);
#if (RT_CHEM_PHOTOION >= 2)
    MPI_Bcast(StellarTbl.log_L_ion_He0,   n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.log_L_ion_He1,   n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.log_L_ion_He2,   n3d, MPI_FLOAT, 0, MPI_COMM_WORLD);
#endif
#endif

    /* 4D wind tables are large — broadcast in chunks to avoid MPI limits */
    {
        size_t chunk = 100000000; /* 100M floats per chunk (~400 MB) */
        for(size_t offset = 0; offset < n4d; offset += chunk) {
            size_t this_chunk = (offset + chunk > n4d) ? (n4d - offset) : chunk;
            MPI_Bcast(StellarTbl.elem_ej_wind_cumulative + offset, (int)this_chunk, MPI_FLOAT, 0, MPI_COMM_WORLD);
        }
#ifdef GALSF_RESOLVEDISM_WINDS
        for(size_t offset = 0; offset < n4d; offset += chunk) {
            size_t this_chunk = (offset + chunk > n4d) ? (n4d - offset) : chunk;
            MPI_Bcast(StellarTbl.surface_abundances + offset, (int)this_chunk, MPI_FLOAT, 0, MPI_COMM_WORLD);
        }
#endif
    }

    MPI_Bcast(StellarTbl.elem_ej_SN_mass,   STBL_NZ * STBL_NM * STBL_NELEM, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.elem_ej_AGB_mass,  STBL_NZ * STBL_NM * STBL_NELEM, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.X_init,            STBL_NZ * STBL_NELEM,           MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.type_ia_yields,    STBL_NZ * STBL_NELEM,           MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(StellarTbl.elem_ej_wind_total, STBL_NZ * STBL_NM * STBL_NELEM, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* Compute grid spacing for O(1) index lookup */
    StellarTbl.log_Z_min = StellarTbl.log_Z[0];
    StellarTbl.log_Z_max = StellarTbl.log_Z[STBL_NZ - 1];
    StellarTbl.dlog_Z    = (StellarTbl.log_Z_max - StellarTbl.log_Z_min) / (STBL_NZ - 1);

    StellarTbl.log_M_min = StellarTbl.log_M[0];
    StellarTbl.log_M_max = StellarTbl.log_M[STBL_NM - 1];
    StellarTbl.dlog_M    = (StellarTbl.log_M_max - StellarTbl.log_M_min) / (STBL_NM - 1);

    StellarTbl.log_age_min = StellarTbl.log_age[0];
    StellarTbl.log_age_max = StellarTbl.log_age[STBL_NAGE - 1];
    StellarTbl.dlog_age    = 0;  /* non-uniform grid — binary search used, dlog_age unused */

    StellarTbl.loaded = 1;
    stbl_build_death_fractions();
#ifdef GALSF_RESOLVEDISM_TYPE_IA
    stellar_ia_fdead_init();
#endif

    /* Post-load fixup: force M_current at ZAMS (first age bin) to equal M_init.
     * Some tracks at the low-mass end don't exactly match the grid M_init. */
    {
        int n_fixed = 0;
        for(int iz = 0; iz < STBL_NZ; iz++) {
            for(int im = 0; im < STBL_NM; im++) {
                float mc0 = StellarTbl.M_current[IDX3(iz, im, 0)];
                float mi  = (float)StellarTbl.M[im];
                if(fabs(mc0 - mi) > 0.001 * mi) {
                    StellarTbl.M_current[IDX3(iz, im, 0)] = mi;
                    /* Also fix the next few age bins if they have the same issue (pre-MS) */
                    for(int ia = 1; ia < DMIN(10, STBL_NAGE); ia++) {
                        float mc_ia = StellarTbl.M_current[IDX3(iz, im, ia)];
                        if(mc_ia > mi * 1.001) StellarTbl.M_current[IDX3(iz, im, ia)] = mi;
                        else break;
                    }
                    n_fixed++;
                }
            }
        }
        if(n_fixed > 0 && ThisTask == 0)
            printf("RESOLVEDISM TABLES: fixed M_current(ZAMS) for %d (Z,M) entries to match M_init\n", n_fixed);
    }

    if(ThisTask == 0) {
        printf("RESOLVEDISM TABLES: stellar tables loaded. Grid: %d Z x %d M x %d ages\n", STBL_NZ, STBL_NM, STBL_NAGE);
        printf("  logZ: [%.3f, %.3f], dlogZ=%.4f\n", StellarTbl.log_Z_min, StellarTbl.log_Z_max, StellarTbl.dlog_Z);
        printf("  logM: [%.3f, %.3f], dlogM=%.4f\n", StellarTbl.log_M_min, StellarTbl.log_M_max, StellarTbl.dlog_M);
        printf("  log_age: [%.3f, %.3f], N=%d (adaptive grid)\n", StellarTbl.log_age_min, StellarTbl.log_age_max, STBL_NAGE);
        printf("  Memory: %.1f MB (3D arrays) + %.1f MB (surface abundances)\n",
               12.0 * n3d * sizeof(float) / 1e6,
               StellarTbl.surface_abundances ? (double)(n3d * STBL_NELEM * sizeof(float)) / 1e6 : 0.0);

        /* ======== Comprehensive table validation (Monte Carlo + grid) ======== */
        printf("  Running table validation...\n");
        int n_warn = 0;

        /* --- Test 1: M_current(ZAMS) = M_init for on-grid and off-grid masses --- */
        {
            int nfail = 0;
            double worst_err = 0, worst_M = 0, worst_Z = 0;
            for(int iz = 0; iz < STBL_NZ; iz++) {
                double logZ_t = StellarTbl.log_Z[iz];
                /* Test on-grid masses */
                for(int im = 0; im < STBL_NM; im++) {
                    double M = StellarTbl.M[im], logM_t = StellarTbl.log_M[im];
                    double Mc = stellar_M_current(logM_t, logZ_t, 2.0);
                    double err = fabs(Mc - M) / M;
                    if(err > 0.01) nfail++;
                    if(err > worst_err) { worst_err = err; worst_M = M; worst_Z = pow(10., logZ_t); }
                }
                /* Test mid-grid masses (between every pair of adjacent grid points) */
                for(int im = 0; im < STBL_NM - 1; im++) {
                    double logM_mid = 0.5 * (StellarTbl.log_M[im] + StellarTbl.log_M[im+1]);
                    double M_mid = pow(10., logM_mid);
                    double Mc = stellar_M_current(logM_mid, logZ_t, 2.0);
                    double err = fabs(Mc - M_mid) / M_mid;
                    if(err > 0.01) nfail++;
                    if(err > worst_err) { worst_err = err; worst_M = M_mid; worst_Z = pow(10., logZ_t); }
                }
            }
            if(nfail > 0) { printf("  WARNING: %d M_current(ZAMS) deviations >1%% (worst: M=%.2f Z=%.4f err=%.2e)\n", nfail, worst_M, worst_Z, worst_err); n_warn++; }
            else printf("  [PASS] M_current(ZAMS) = M_init for all on-grid and mid-grid masses (worst err=%.2e)\n", worst_err);
        }

        /* --- Test 2: M_current monotonically decreases with age (no spurious jumps from corner mixing) --- */
        {
            int nfail = 0; double worst_jump = 0; double worst_M2 = 0;
            /* Test at mid-grid masses where interpolation mixing is strongest */
            for(int im = 0; im < STBL_NM - 1; im++) {
                double logM_mid = 0.5 * (StellarTbl.log_M[im] + StellarTbl.log_M[im+1]);
                double M_mid = pow(10., logM_mid);
                if(M_mid < 8.0) continue; /* only test massive stars with significant winds */
                for(int iz = 0; iz < STBL_NZ; iz++) {
                    double logZ_t = StellarTbl.log_Z[iz];
                    double lt = stellar_lifetime(logM_mid, logZ_t);
                    if(lt <= 0) continue;
                    double Mc_prev = M_mid;
                    int nstep = 50;
                    for(int s = 1; s <= nstep; s++) {
                        double age = lt * 0.99 * s / nstep;
                        if(age < 100) age = 100;
                        double Mc = stellar_M_current(logM_mid, logZ_t, log10(age));
                        if(Mc > Mc_prev * 1.01 && Mc_prev > 0) { /* allow 1% numerical noise */
                            double jump = (Mc - Mc_prev) / Mc_prev;
                            if(jump > worst_jump) { worst_jump = jump; worst_M2 = M_mid; }
                            nfail++;
                            break; /* one failure per (M,Z) pair is enough */
                        }
                        Mc_prev = Mc;
                    }
                }
            }
            if(nfail > 0) { printf("  WARNING: %d M_current non-monotonic cases (worst jump=%.2e at M=%.1f)\n", nfail, worst_jump, worst_M2); n_warn++; }
            else printf("  [PASS] M_current monotonically decreasing with age for all mid-grid massive stars\n");
        }

        /* --- Test 3: Surface abundances nonzero for all living stars (mid-grid, near lifetime boundary) --- */
        {
            int nfail = 0;
            for(int im = 0; im < STBL_NM - 1; im++) {
                double logM_mid = 0.5 * (StellarTbl.log_M[im] + StellarTbl.log_M[im+1]);
                double M_mid = pow(10., logM_mid);
                if(M_mid < 8.0) continue;
                for(int iz = 0; iz < STBL_NZ; iz++) {
                    double logZ_t = StellarTbl.log_Z[iz];
                    double lt = stellar_lifetime(logM_mid, logZ_t);
                    if(lt <= 0) continue;
                    /* Test at 90%, 95%, 99% of lifetime */
                    double fracs[] = {0.90, 0.95, 0.99};
                    for(int f = 0; f < 3; f++) {
                        double age = lt * fracs[f];
                        if(age < 100) continue;
                        double Z_surf = 0;
                        for(int kk = ELEM_C; kk < STBL_NELEM; kk++)
                            Z_surf += stellar_surface_abundance(logM_mid, logZ_t, log10(age), kk);
                        if(Z_surf <= 0) {
                            nfail++;
                            if(nfail <= 3) printf("  WARNING: Z_surface=0 at %.0f%% lifetime for M=%.2f Z=%.4f\n", fracs[f]*100, M_mid, pow(10., logZ_t));
                            (void)M_mid; /* worst case already printed above */
                        }
                    }
                }
            }
            if(nfail > 0) { printf("  WARNING: %d surface abundance=0 cases for living mid-grid stars\n", nfail); n_warn++; }
            else printf("  [PASS] Surface abundances > 0 for all living mid-grid stars at 90/95/99%% lifetime\n");
        }

        /* --- Test 5: Lifetime monotonically decreases with mass at each Z (M >= 0.5 only) --- */
        {
            int nfail = 0, nfail_lowmass = 0;
            for(int iz = 0; iz < STBL_NZ; iz++) {
                double lt_prev = 1e30;
                for(int im = 0; im < STBL_NM; im++) {
                    double lt = StellarTbl.lifetime_yr[IDX2(iz, im)];
                    if(lt > lt_prev * 1.05) {
                        if(StellarTbl.M[im] < 0.5) { nfail_lowmass++; }
                        else {
                            nfail++;
                            if(nfail <= 3) printf("  WARNING: lifetime not monotonic at Z=%.4f M=%.1f (%.3e > %.3e)\n",
                                pow(10., StellarTbl.log_Z[iz]), StellarTbl.M[im], lt, lt_prev);
                        }
                    }
                    lt_prev = lt;
                }
            }
            if(nfail > 0) { printf("  WARNING: %d lifetime non-monotonic entries (M>=0.5)\n", nfail); n_warn++; }
            else printf("  [PASS] Lifetime monotonically decreasing with mass for M>=0.5 at all Z\n");
            if(nfail_lowmass > 0) printf("  [INFO] %d lifetime non-monotonic entries for M<0.5 (irrelevant — lifetimes > Hubble time)\n", nfail_lowmass);
        }

        /* --- Test 6: Ionizing luminosity reasonable for massive stars at mid-lifetime --- */
        {
            int nfail = 0;
            for(int iz = 0; iz < STBL_NZ; iz++) {
                double logZ_t = StellarTbl.log_Z[iz];
                for(int im = 0; im < STBL_NM; im++) {
                    double M = StellarTbl.M[im];
                    if(M < 20.0) continue;
                    double lt = StellarTbl.lifetime_yr[IDX2(iz, im)];
                    if(lt <= 0) continue;
                    double log_age_mid = log10(lt * 0.5); /* mid-lifetime — star is on MS */
                    double logQ = stellar_log_Q_ion(StellarTbl.log_M[im], logZ_t, log_age_mid);
                    double logL = stellar_log_L_bol(StellarTbl.log_M[im], logZ_t, log_age_mid);
                    double logLFUV = stellar_log_L_FUV(StellarTbl.log_M[im], logZ_t, log_age_mid);
                    double logLLW = stellar_log_L_LW(StellarTbl.log_M[im], logZ_t, log_age_mid);
                    if(logQ < 44.0) { nfail++; if(nfail<=3) printf("  WARNING: log_Q_ion=%.1f < 44 at mid-life for M=%.0f Z=%.4f\n", logQ, M, pow(10.,logZ_t)); }
                    if(logL < 37.0) { nfail++; if(nfail<=3) printf("  WARNING: log_Lbol=%.1f < 37 at mid-life for M=%.0f Z=%.4f\n", logL, M, pow(10.,logZ_t)); }
                    if(logLFUV < 30.0) { nfail++; if(nfail<=3) printf("  WARNING: log_L_FUV=%.1f < 30 at mid-life for M=%.0f Z=%.4f\n", logLFUV, M, pow(10.,logZ_t)); }
                    if(logLLW < 30.0) { nfail++; if(nfail<=3) printf("  WARNING: log_L_LW=%.1f < 30 at mid-life for M=%.0f Z=%.4f\n", logLLW, M, pow(10.,logZ_t)); }
                }
            }
            if(nfail > 0) { printf("  WARNING: %d unreasonable luminosity/Q_ion values for M>=20\n", nfail); n_warn++; }
            else printf("  [PASS] Ionizing luminosity and L_bol reasonable for all massive stars\n");
        }

        /* --- Test 7: Monte Carlo IMF draw — check interpolation at random masses --- */
        {
            int ntest = 100000;
            int n_mcur_fail = 0, n_surf_fail = 0, n_mono_fail = 0;
            double worst_mcur = 0;
            unsigned long seed = 12345;
            for(int it = 0; it < ntest; it++) {
                /* Simple LCG random for reproducibility without GSL */
                seed = seed * 1103515245 + 12345;
                double u1 = (double)((seed >> 16) & 0x7FFF) / 32767.0;
                seed = seed * 1103515245 + 12345;
                double u2 = (double)((seed >> 16) & 0x7FFF) / 32767.0;
                /* Draw from mass-weighted Kroupa CDF */
                double M_min = 0.08, M_max_t = 350.0;
                double M = pow((pow(M_max_t, 0.7) - pow(M_min, 0.7)) * u1 + pow(M_min, 0.7), 1.0 / 0.7);
                double logM_t = log10(M);
                /* Random Z from grid range */
                double logZ_t = StellarTbl.log_Z_min + u2 * (StellarTbl.log_Z_max - StellarTbl.log_Z_min);

                /* Check M_current at ZAMS */
                double Mc = stellar_M_current(logM_t, logZ_t, 2.0);
                double err = fabs(Mc - M) / M;
                if(err > worst_mcur) worst_mcur = err;
                if(err > 0.02) n_mcur_fail++;

                /* For massive stars: check surface abundances near death */
                if(M >= 8.0) {
                    double lt = stellar_lifetime(logM_t, logZ_t);
                    if(lt > 0) {
                        double age95 = lt * 0.95;
                        if(age95 > 100) {
                            double Z_surf = 0;
                            for(int kk = ELEM_C; kk < STBL_NELEM; kk++)
                                Z_surf += stellar_surface_abundance(logM_t, logZ_t, log10(age95), kk);
                            if(Z_surf <= 0) n_surf_fail++;
                        }
                        /* Check M_current monotonicity (3 age samples) */
                        double Mc1 = stellar_M_current(logM_t, logZ_t, log10(DMAX(lt*0.3, 100)));
                        double Mc2 = stellar_M_current(logM_t, logZ_t, log10(DMAX(lt*0.6, 100)));
                        double Mc3 = stellar_M_current(logM_t, logZ_t, log10(DMAX(lt*0.9, 100)));
                        if(Mc2 > Mc1 * 1.01 || Mc3 > Mc2 * 1.01) n_mono_fail++;
                    }
                }
            }
            printf("  Monte Carlo validation (%d random stars):\n", ntest);
            if(n_mcur_fail > 0) { printf("    WARNING: %d M_current(ZAMS) errors >2%% (worst=%.2e)\n", n_mcur_fail, worst_mcur); n_warn++; }
            else printf("    [PASS] M_current(ZAMS) within 2%% for all draws (worst=%.2e)\n", worst_mcur);
            if(n_surf_fail > 0) { printf("    WARNING: %d surface abundance=0 at 95%% lifetime for M>=8\n", n_surf_fail); n_warn++; }
            else printf("    [PASS] Surface abundances > 0 at 95%% lifetime for all M>=8 draws\n");
            if(n_mono_fail > 0) { printf("    WARNING: %d M_current non-monotonic cases\n", n_mono_fail); n_warn++; }
            else printf("    [PASS] M_current monotonic (30%%->60%%->90%% lifetime) for all M>=8 draws\n");
        }

        /* --- Test 8: Remnant mass sanity --- */
        {
            int nfail = 0, nprint = 0;
            for(int iz = 0; iz < STBL_NZ; iz++) {
                for(int im = 0; im < STBL_NM; im++) {
                    double M = StellarTbl.M[im];
                    int rt = StellarTbl.remnant_type[IDX2(iz, im)];
                    double rm = StellarTbl.remnant_mass[IDX2(iz, im)];
                    double Z = pow(10., StellarTbl.log_Z[iz]);
                    /* Remnant mass must be < M_init */
                    if(rm > M * 1.01) {
                        if(nprint < 3) printf("  WARNING: remnant_mass=%.2f > M_init=%.2f at Z=%.4f (type=%d)\n", rm, M, Z, rt);
                        nfail++; nprint++;
                    }
                    /* Remnant mass must be > 0 for non-PISN */
                    if(rt != REM_PISN && rm <= 0 && M >= 0.5) {
                        if(nprint < 6) printf("  WARNING: remnant_mass=0 for non-PISN M=%.2f Z=%.4f type=%d\n", M, Z, rt);
                        nfail++; nprint++;
                    }
                    /* PISN must have rm=0 */
                    if(rt == REM_PISN && rm > 0.01) {
                        if(nprint < 9) printf("  WARNING: PISN with remnant_mass=%.2f at M=%.1f Z=%.4f\n", rm, M, Z);
                        nfail++; nprint++;
                    }
                    /* PPISN remnant must be massive BH (>30 Msun) */
                    if(rt == REM_PPISN && rm < 30.0) {
                        if(nprint < 12) printf("  WARNING: PPISN with remnant_mass=%.2f < 30 Msun at M=%.1f Z=%.4f\n", rm, M, Z);
                        nfail++; nprint++;
                    }
                    /* Remnant mass continuity: check jump to next mass grid point */
                    if(im > 0) {
                        int rt_prev = StellarTbl.remnant_type[IDX2(iz, im-1)];
                        double rm_prev = StellarTbl.remnant_mass[IDX2(iz, im-1)];
                        /* Only check continuity within same remnant type and for explosive types */
                        if(rt == rt_prev && rt != REM_WD && rt != REM_FSN && rt != REM_DBH && rm_prev > 1.0 && rm > 1.0) {
                            double ratio = rm / rm_prev;
                            if(ratio < 0.1 || ratio > 10.0) {
                                if(nprint < 15) printf("  WARNING: remnant mass jump %.2f->%.2f (x%.1f) between M=%.1f->%.1f at Z=%.4f type=%d\n",
                                    rm_prev, rm, ratio, StellarTbl.M[im-1], M, Z, rt);
                                nfail++; nprint++;
                            }
                        }
                    }
                }
            }
            if(nfail > 0) { printf("  WARNING: %d remnant mass inconsistencies\n", nfail); n_warn++; }
            else printf("  [PASS] Remnant mass consistent for all (Z,M): 0 < rem < M_init (PISN=0)\n");
        }

        /* --- Test 8b: Ejecta metallicity: wind + SN ejecta over the lifetime (as injected) --- */
        {
            int nfail = 0; double zej_max = 0;
            for(int iz = 0; iz < STBL_NZ; iz++) {
                for(int im = 0; im < STBL_NM; im++) {
                    int rt = StellarTbl.remnant_type[IDX2(iz, im)];
                    if(StellarTbl.M[im] < 8.0 || rt == REM_WD || rt == REM_PISN) continue; /* PISN: full disruption, legitimately metal-rich */
                    double log_end = log10(DMAX(StellarTbl.lifetime_yr[IDX2(iz, im)], 100.)), m_tot = 0, m_met = 0;
                    for(int kk = 0; kk < STBL_NELEM; kk++) {
                        double m_k = StellarTbl.elem_ej_SN_mass[IDX2(iz, im) * STBL_NELEM + kk] + stellar_elem_ej_wind_cumulative(StellarTbl.log_M[im], StellarTbl.log_Z[iz], log_end, kk);
                        m_tot += m_k; if(kk >= ELEM_C) m_met += m_k;
                    }
                    if(m_tot < 0.1) continue;
                    double Z_ej = m_met / m_tot;
                    if(Z_ej > zej_max) zej_max = Z_ej;
                    if(Z_ej > 0.5) {
                        if(nfail < 5) printf("  WARNING: lifetime ejecta Z=%.3f at M=%.1f Z=%.4f type=%d Mej=%.1f\n", Z_ej, StellarTbl.M[im], pow(10., StellarTbl.log_Z[iz]), rt, m_tot);
                        nfail++;
                    }
                }
            }
            if(nfail > 0) { printf("  WARNING: %d entries with ejecta Z > 50%%\n", nfail); n_warn++; }
            else printf("  [PASS] Ejecta metallicity < 50%% for all massive stars (wind + SN ejecta over the lifetime, max Z_ej=%.3f)\n", zej_max);
        }

        /* --- Test 9: Ejecta mass budget: SN (or AGB) ejecta + lifetime winds = M_init - M_remnant --- */
        {
            int nfail = 0; double worst = 0, worst_M = 0;
            for(int iz = 0; iz < STBL_NZ; iz++) {
                for(int im = 0; im < STBL_NM; im++) {
                    int rt = StellarTbl.remnant_type[IDX2(iz, im)];
                    const double *ej = (rt == REM_WD) ? StellarTbl.elem_ej_AGB_mass : StellarTbl.elem_ej_SN_mass;
                    double log_end = log10(DMAX(StellarTbl.lifetime_yr[IDX2(iz, im)], 100.)), m_ej = 0;
                    for(int kk = 0; kk < STBL_NELEM; kk++) {m_ej += ej[IDX2(iz, im) * STBL_NELEM + kk] + stellar_elem_ej_wind_cumulative(StellarTbl.log_M[im], StellarTbl.log_Z[iz], log_end, kk);}
                    double imbal = fabs(m_ej - (StellarTbl.M[im] - StellarTbl.remnant_mass[IDX2(iz, im)])) / StellarTbl.M[im];
                    if(imbal > worst) {worst = imbal; worst_M = StellarTbl.M[im];}
                    if(imbal > 1e-3) nfail++;
                }
            }
            if(nfail > 0) { printf("  WARNING: %d entries where ejecta + winds differ from M_init - M_remnant by > 0.1%% (worst %.2e at M=%.1f); feedback rescales the ejecta to the star's mass\n", nfail, worst, worst_M); n_warn++; }
            else printf("  [PASS] Ejecta mass budget: table SN/AGB ejecta + lifetime winds = M_init - M_remnant to %.1e (worst)\n", worst);
        }

        /* --- Test 10: SN and AGB element ejecta finite and non-negative --- */
        {
            int nfail = 0, n = STBL_NZ * STBL_NM * STBL_NELEM;
            for(int q = 0; q < n; q++) {
                double sn = StellarTbl.elem_ej_SN_mass[q], agb = StellarTbl.elem_ej_AGB_mass[q];
                if(!(sn >= 0 && isfinite(sn)) || !(agb >= 0 && isfinite(agb))) {
                    if(nfail < 3) printf("  WARNING: element ejecta SN=%g AGB=%g at (Z,M,elem) flat index %d\n", sn, agb, q);
                    nfail++;
                }
            }
            if(nfail > 0) { printf("  WARNING: %d negative or non-finite element ejecta entries\n", nfail); n_warn++; }
            else printf("  [PASS] SN and AGB element ejecta finite and >= 0 for all %d entries\n", 2 * n);
        }

        /* --- Test 11: Lifetime within age grid range (M >= 0.8 only — lower mass stars can exceed Hubble time at low Z) --- */
        {
            int nfail = 0, nfail_lowmass = 0;
            double age_max = pow(10., StellarTbl.log_age_max);
            for(int iz = 0; iz < STBL_NZ; iz++) {
                for(int im = 0; im < STBL_NM; im++) {
                    double lt = StellarTbl.lifetime_yr[IDX2(iz, im)];
                    if(lt > age_max * 1.1) {
                        if(StellarTbl.M[im] < 0.8) { nfail_lowmass++; }
                        else {
                            nfail++;
                            if(nfail <= 3) printf("  WARNING: lifetime %.3e yr > age_max %.3e yr at M=%.2f Z=%.4f\n",
                                lt, age_max, StellarTbl.M[im], pow(10., StellarTbl.log_Z[iz]));
                        }
                    }
                }
            }
            if(nfail > 0) { printf("  WARNING: %d lifetimes exceed age grid range (M>=0.8)\n", nfail); n_warn++; }
            else printf("  [PASS] All lifetimes within age grid range for M>=0.8\n");
            if(nfail_lowmass > 0) printf("  [INFO] %d low-mass (M<0.8) lifetimes exceed age grid (expected — these stars can outlive the Hubble time at low Z)\n", nfail_lowmass);
        }

        /* --- Test 12: AGB ejecta — C enrichment from 3rd dredge-up (M=2-4 Msun) --- */
        {
            int n_checked = 0, n_c_enriched = 0;
            for(int iz = 0; iz < STBL_NZ; iz++) {
                for(int im = 0; im < STBL_NM; im++) {
                    double M = StellarTbl.M[im];
                    if(M < 2.0 || M > 4.0) continue;
                    int rt = StellarTbl.remnant_type[IDX2(iz, im)];
                    if(rt != 0) continue; /* WD only */
                    double m_ej = 0;
                    for(int kk = 0; kk < STBL_NELEM; kk++) m_ej += StellarTbl.elem_ej_AGB_mass[IDX2(iz, im) * STBL_NELEM + kk];
                    if(m_ej <= 0) continue;
                    n_checked++;
                    if(StellarTbl.elem_ej_AGB_mass[IDX2(iz, im) * STBL_NELEM + ELEM_C] > StellarTbl.X_init[iz * STBL_NELEM + ELEM_C] * m_ej) n_c_enriched++; /* ejecta C fraction above birth */
                }
            }
            if(n_checked > 0) {
                double frac = (double)n_c_enriched / n_checked * 100;
                if(frac < 50) { printf("  WARNING: only %.0f%% of AGB stars (2-4 Msun) eject C above their birth fraction (expected ~100%%)\n", frac); n_warn++; }
                else printf("  [PASS] AGB C enrichment: %.0f%% of 2-4 Msun WD stars eject C above their birth fraction (%d/%d)\n", frac, n_c_enriched, n_checked);
            }
        }

        /* --- Test 13: Cross-Z smoothness — same mass at adjacent Z shouldn't differ wildly --- */
        {
            int nfail = 0;
            for(int iz = 0; iz < STBL_NZ - 1; iz++) {
                for(int im = 0; im < STBL_NM; im++) {
                    double M = StellarTbl.M[im];
                    if(M < 8.0) continue;
                    double lt1 = StellarTbl.lifetime_yr[IDX2(iz, im)];
                    double lt2 = StellarTbl.lifetime_yr[IDX2(iz+1, im)];
                    if(lt1 <= 0 || lt2 <= 0) continue;
                    double ratio = lt1 / lt2;
                    if(ratio > 3.0 || ratio < 0.33) { /* factor 3 jump between adjacent Z */
                        if(nfail < 3) printf("  WARNING: lifetime jump x%.1f between Z=%.4f and Z=%.4f at M=%.1f\n",
                            ratio, pow(10., StellarTbl.log_Z[iz]), pow(10., StellarTbl.log_Z[iz+1]), M);
                        nfail++;
                    }
                }
            }
            if(nfail > 0) { printf("  WARNING: %d sharp lifetime jumps between adjacent Z bins\n", nfail); n_warn++; }
            else printf("  [PASS] Lifetime smooth across Z (no jumps > 3x between adjacent bins)\n");
        }

        /* --- Test 14: Q_ion = 0 after death (age clamping works for luminosity) --- */
        {
            int nfail = 0;
            for(int im = 0; im < STBL_NM; im++) {
                double M = StellarTbl.M[im];
                if(M < 20.0) continue;
                for(int iz = 0; iz < STBL_NZ; iz++) {
                    double logM_t = StellarTbl.log_M[im], logZ_t = StellarTbl.log_Z[iz];
                    double lt = StellarTbl.lifetime_yr[IDX2(iz, im)];
                    if(lt <= 0) continue;
                    double age_dead = lt * 1.5; /* 50% past death */
                    if(age_dead < 100) continue;
                    double logQ = stellar_log_Q_ion(logM_t, logZ_t, log10(age_dead));
                    if(logQ > 40.0) { /* should be ~0, definitely not > 10^40 photons/s */
                        if(nfail < 3) printf("  WARNING: log_Q_ion=%.1f for dead star M=%.0f Z=%.4f (age=1.5*lifetime)\n",
                            logQ, M, pow(10., logZ_t));
                        nfail++;
                    }
                }
            }
            if(nfail > 0) { printf("  WARNING: %d dead stars with significant Q_ion\n", nfail); n_warn++; }
            else printf("  [PASS] Q_ion negligible for all dead stars (age > lifetime)\n");
        }

        /* --- Test 15: Monte Carlo — wind surface composition matches birth Z at ZAMS --- */
        {
            int ntest_w = 10000;
            int nfail_zbirth = 0;
            unsigned long seed_w = 54321;
            for(int it = 0; it < ntest_w; it++) {
                seed_w = seed_w * 1103515245 + 12345;
                double u1 = (double)((seed_w >> 16) & 0x7FFF) / 32767.0;
                seed_w = seed_w * 1103515245 + 12345;
                double u2 = (double)((seed_w >> 16) & 0x7FFF) / 32767.0;
                double M = pow((pow(350.0, 0.7) - pow(8.0, 0.7)) * u1 + pow(8.0, 0.7), 1.0 / 0.7);
                double logM_t = log10(M);
                double logZ_t = StellarTbl.log_Z_min + u2 * (StellarTbl.log_Z_max - StellarTbl.log_Z_min);
                /* At ZAMS (age=100 yr), surface Z should be close to birth Z */
                double Z_surf = 0;
                for(int kk = ELEM_C; kk < STBL_NELEM; kk++)
                    Z_surf += stellar_surface_abundance(logM_t, logZ_t, 2.0, kk); /* log10(100)=2 */
                double Z_birth = pow(10., logZ_t);
                if(Z_surf > 0 && Z_birth > 0) {
                    double ratio = Z_surf / Z_birth;
                    if(ratio < 0.3 || ratio > 3.0) nfail_zbirth++;
                }
            }
            if(nfail_zbirth > 0) { printf("  WARNING: %d/%d stars have ZAMS surface Z differing >3x from birth Z\n", nfail_zbirth, ntest_w); n_warn++; }
            else printf("  [PASS] ZAMS surface metallicity matches birth Z within 3x for all %d random M>=8 draws\n", ntest_w);
        }

        if(n_warn == 0) printf("  === All %d table validation tests PASSED ===\n", 15);
        else printf("  === Table validation: %d WARNINGS out of 15 tests — check above ===\n", n_warn);
    }
}


void resolvedism_free_stellar_tables(void)
{
#ifdef GALSF_RESOLVEDISM_WINDS
    if(StellarTbl.surface_abundances) { myfree(StellarTbl.surface_abundances); StellarTbl.surface_abundances = NULL; }
#endif
    if(StellarTbl.elem_ej_wind_cumulative) { myfree(StellarTbl.elem_ej_wind_cumulative); StellarTbl.elem_ej_wind_cumulative = NULL; }
#if defined(RADTRANSFER) || defined(TREE_RAY_PI)
    if(StellarTbl.log_L_ion_He2)   { myfree(StellarTbl.log_L_ion_He2);   StellarTbl.log_L_ion_He2 = NULL; }
    if(StellarTbl.log_L_ion_He1)   { myfree(StellarTbl.log_L_ion_He1);   StellarTbl.log_L_ion_He1 = NULL; }
    if(StellarTbl.log_L_ion_He0)   { myfree(StellarTbl.log_L_ion_He0);   StellarTbl.log_L_ion_He0 = NULL; }
    if(StellarTbl.log_L_ion_H0)    { myfree(StellarTbl.log_L_ion_H0);    StellarTbl.log_L_ion_H0 = NULL; }
    if(StellarTbl.log_L_ion_tot)   { myfree(StellarTbl.log_L_ion_tot);   StellarTbl.log_L_ion_tot = NULL; }
#endif
    if(StellarTbl.logR_cm)         { myfree(StellarTbl.logR_cm);         StellarTbl.logR_cm = NULL; }
    if(StellarTbl.log_L_bol)       { myfree(StellarTbl.log_L_bol);       StellarTbl.log_L_bol = NULL; }
    if(StellarTbl.log_L_FUV_total) { myfree(StellarTbl.log_L_FUV_total); StellarTbl.log_L_FUV_total = NULL; }
    if(StellarTbl.log_L_LW)        { myfree(StellarTbl.log_L_LW);        StellarTbl.log_L_LW = NULL; }
    if(StellarTbl.log_L_FUV)       { myfree(StellarTbl.log_L_FUV);       StellarTbl.log_L_FUV = NULL; }
    if(StellarTbl.log_Q_ion)       { myfree(StellarTbl.log_Q_ion);       StellarTbl.log_Q_ion = NULL; }
    if(StellarTbl.v_wind)          { myfree(StellarTbl.v_wind);          StellarTbl.v_wind = NULL; }
    if(StellarTbl.M_current)       { myfree(StellarTbl.M_current);       StellarTbl.M_current = NULL; }
    StellarTbl.loaded = 0;
}


/* ========================================================================
 *  Public interpolation functions
 * ======================================================================== */

/* --- 2D bilinear (logM, logZ) for scalar quantities --- */

double stellar_lifetime(double logM, double logZ)
{
    return interp2d(StellarTbl.lifetime_yr, logM, logZ);
}

double stellar_remnant_mass(double logM, double logZ)
{
    return interp2d_rt_aware(StellarTbl.remnant_mass, logM, logZ);
}

int stellar_remnant_type(double logM, double logZ)
{
    /* Nearest-neighbor for discrete values */
    int iz, im; double fz, fm;
    stbl_idx_Z(logZ, &iz, &fz);
    stbl_idx_M(logM, &im, &fm);
    int iz_near = (fz > 0.5) ? iz + 1 : iz;
    int im_near = (fm > 0.5) ? im + 1 : im;
    if(iz_near >= STBL_NZ) iz_near = STBL_NZ - 1;
    if(im_near >= STBL_NM) im_near = STBL_NM - 1;
    return StellarTbl.remnant_type[IDX2(iz_near, im_near)];
}

double stellar_M_preSN(double logM, double logZ)
{
    return interp2d_rt_aware(StellarTbl.M_preSN, logM, logZ);
}

/* Death ejecta as fractions of the mass at death: e_k = ej_k / (rem + sum ej) per grid star (AGB table for WD remnants; PISN
 * rem = 0; without WINDS the lifetime winds are part of ej). Interpolated like the other remnant-type quantities, so
 * m_k = e_k M_death and rem = M_death - sum m_k add up to the star's mass at any (M, Z); zero-ejecta collapses eject 0. */
static double DeathEjFrac[STBL_NZ * STBL_NM * STBL_NELEM];

static void stbl_build_death_fractions(void)
{
    for(int iz = 0; iz < STBL_NZ; iz++) {
        for(int im = 0; im < STBL_NM; im++) {
            int rt = StellarTbl.remnant_type[IDX2(iz, im)];
            const double *ej = (rt == REM_WD) ? StellarTbl.elem_ej_AGB_mass : StellarTbl.elem_ej_SN_mass;
#ifndef GALSF_RESOLVEDISM_WINDS
            double log_end = log10(DMAX(StellarTbl.lifetime_yr[IDX2(iz, im)], 100.0));
#endif
            double e[STBL_NELEM], sum = 0;
            for(int k = 0; k < STBL_NELEM; k++) {
                e[k] = DMAX(ej[IDX2(iz, im) * STBL_NELEM + k], 0);
#ifndef GALSF_RESOLVEDISM_WINDS
                e[k] += stellar_elem_ej_wind_cumulative(StellarTbl.log_M[im], StellarTbl.log_Z[iz], log_end, k);
#endif
                sum += e[k];
            }
            double D = sum + ((rt == REM_PISN) ? 0 : DMAX(StellarTbl.remnant_mass[IDX2(iz, im)], 0));
            for(int k = 0; k < STBL_NELEM; k++) {DeathEjFrac[IDX2(iz, im) * STBL_NELEM + k] = (D > 0) ? e[k] / D : 0;}
        }
    }
}

/* Element ejecta m_k [Msun] of a star holding M_death [Msun] at death; returns the remnant mass, M_death - sum m_k. */
double stellar_death_ejecta(double logM, double logZ, double M_death, double *m_k)
{
    double sum = 0, Mej = 0;
    for(int k = 0; k < STBL_NELEM; k++) {m_k[k] = DMAX(interp2d_elem_rt_aware(DeathEjFrac, logM, logZ, k), 0); sum += m_k[k];}
    int rt = stellar_remnant_type(logM, logZ);
    double norm = (rt == REM_PISN || sum > 1) ? ((sum > 0) ? 1 / sum : 0) : 1; /* PISN: complete disruption */
    for(int k = 0; k < STBL_NELEM; k++) {m_k[k] *= norm * DMAX(M_death, 0); Mej += m_k[k];}
    return (rt == REM_PISN) ? 0 : DMAX(M_death, 0) - Mej;
}

/* --- PMS duration / feedback delay (2D bilinear) --- */

double stellar_t_PMS(double logM, double logZ)
{
    return interp2d(StellarTbl.t_PMS, logM, logZ);
}

/* --- Phase transition times (2D bilinear) --- */

double stellar_t_MS_start(double logM, double logZ)     { return interp2d(StellarTbl.t_MS_start, logM, logZ); }
double stellar_t_MS_end(double logM, double logZ)        { return interp2d(StellarTbl.t_MS_end, logM, logZ); }
double stellar_t_RGB_start(double logM, double logZ)     { return interp2d(StellarTbl.t_RGB_start, logM, logZ); }
double stellar_t_CHeB_start(double logM, double logZ)    { return interp2d(StellarTbl.t_CHeB_start, logM, logZ); }
double stellar_t_AGB_start(double logM, double logZ)     { return interp2d(StellarTbl.t_AGB_start, logM, logZ); }
double stellar_t_AGB_end(double logM, double logZ)        { return interp2d(StellarTbl.t_AGB_end, logM, logZ); }
double stellar_t_postAGB_start(double logM, double logZ) { return interp2d(StellarTbl.t_postAGB_start, logM, logZ); }
double stellar_t_WR_start(double logM, double logZ)       { return interp2d(StellarTbl.t_WR_start, logM, logZ); }

int stellar_phase_at_age(double logM, double logZ, double age_yr)
{
    /* Determine evolutionary phase from transition timestamps.
     * Returns: 0=PMS, 1=MS, 2=HG/SGB, 3=RGB, 4=CHeB, 5=AGB, 6=post-AGB/WR, 7=dead */
    double lt = stellar_lifetime(logM, logZ);
    if(age_yr >= lt) return 7;  /* dead */

    double t_ms_s  = stellar_t_MS_start(logM, logZ);
    double t_ms_e  = stellar_t_MS_end(logM, logZ);
    double t_rgb   = stellar_t_RGB_start(logM, logZ);
    double t_cheb  = stellar_t_CHeB_start(logM, logZ);
    double t_agb_s = stellar_t_AGB_start(logM, logZ);
    double t_agb_e = stellar_t_AGB_end(logM, logZ);
    double t_pagb  = stellar_t_postAGB_start(logM, logZ);
    double t_wr    = stellar_t_WR_start(logM, logZ);

    /* Post-AGB / WR (phase 6) — check first since it overrides late phases */
    if(t_pagb > 0 && age_yr >= t_pagb) return 6;
    if(t_wr   > 0 && age_yr >= t_wr)   return 6;

    /* Walk forward through phases */
    if(t_agb_s > 0 && age_yr >= t_agb_s && (t_agb_e <= 0 || age_yr <= t_agb_e)) return 5;
    if(t_cheb  > 0 && age_yr >= t_cheb)  return 4;
    if(t_rgb   > 0 && age_yr >= t_rgb)   return 3;
    if(t_ms_e  > 0 && age_yr >= t_ms_e)  return 2;  /* HG/SGB */
    if(t_ms_s  > 0 && age_yr >= t_ms_s)  return 1;  /* MS */
    return 0;  /* PMS */
}

/* --- 3D trilinear (logM, logZ, log_age) --- */

double stellar_M_current(double logM, double logZ, double log_age)
{
    /* Interpolate M_current/M_init (fractional mass remaining) then scale by
       the queried mass, so off-grid masses always get M_current <= M_drawn at
       ZAMS and the wind mass-loss detection works correctly.
       Per-corner age clamping: each (iz,im) corner has a different lifetime.
       If the queried age exceeds a corner's lifetime, clamp to the last alive age
       to avoid mixing pre-death M_current with post-death remnant mass. */
    int iz, im; double fz, fm;
    stbl_idx_Z(logZ, &iz, &fz);
    stbl_idx_M(logM, &im, &fm);

    double Mstar = pow(10.0, logM);
    int iz_c[4] = {iz, iz, iz+1, iz+1};
    int im_c[4] = {im, im+1, im, im+1};
#ifdef GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP
    const double log_lt_star = stbl_log_lifetime(logM, logZ);
#endif
    double M_grid[4] = {StellarTbl.M[im], StellarTbl.M[im+1], StellarTbl.M[im], StellarTbl.M[im+1]};
    double corners[4];

    for(int c = 0; c < 4; c++) {
        double lt = StellarTbl.lifetime_yr[IDX2(iz_c[c], im_c[c])];
#ifdef GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP
        double la_c = stbl_corner_log_age(log_age, log_lt_star, iz_c[c], im_c[c]); /* same fraction of each grid star's life */
        double log_age_c = (lt > 0 && pow(10.0, la_c) > lt) ? log10(lt) : la_c;
#else
        double log_age_c = (lt > 0 && pow(10.0, log_age) > lt) ? log10(lt) : log_age;
#endif
        int ia_c; double fa_c;
        stbl_idx_age(log_age_c, &ia_c, &fa_c);
        double Mg = (M_grid[c] > 0) ? M_grid[c] : 1e-30;
        double f0 = StellarTbl.M_current[IDX3(iz_c[c], im_c[c], ia_c  )] / Mg;
        double f1 = StellarTbl.M_current[IDX3(iz_c[c], im_c[c], ia_c+1)] / Mg;
        corners[c] = f0*(1-fa_c) + f1*fa_c;
    }

    double c0 = corners[0]*(1-fm) + corners[1]*fm;
    double c1 = corners[2]*(1-fm) + corners[3]*fm;
    double frac = c0*(1-fz) + c1*fz;

    return Mstar * DMAX(frac, 0.0);
}

double stellar_v_wind(double logM, double logZ, double log_age)
{
    int iz, im; double fz, fm;
    stbl_idx_Z(logZ, &iz, &fz);
    stbl_idx_M(logM, &im, &fm);
#ifdef GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP
    const double log_lt_star = stbl_log_lifetime(logM, logZ);
#endif
    double c[2][2];
    for(int a = 0; a < 2; a++) for(int b = 0; b < 2; b++) {
#ifdef GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP
        double la_c = stbl_corner_log_age(log_age, log_lt_star, iz + a, im + b); /* same fraction of each grid star's life */
#else
        double la_c = log_age;
#endif
        c[a][b] = resolvedism_v_wind_star(&StellarTbl.v_wind[IDX3(iz + a, im + b, 0)], 1, StellarTbl.log_age, STBL_NAGE,
                                          StellarTbl.lifetime_yr[IDX2(iz + a, im + b)], la_c);
    }
    return (c[0][0]*(1-fm) + c[0][1]*fm)*(1-fz) + (c[1][0]*(1-fm) + c[1][1]*fm)*fz;
}

double stellar_log_Q_ion(double logM, double logZ, double log_age)
{
    return STBL_INTERP3D_LOG(StellarTbl.log_Q_ion, logM, logZ, log_age);
}

double stellar_log_L_FUV(double logM, double logZ, double log_age)
{
    return STBL_INTERP3D_LOG(StellarTbl.log_L_FUV, logM, logZ, log_age);
}

double stellar_log_L_LW(double logM, double logZ, double log_age)
{
    return STBL_INTERP3D_LOG(StellarTbl.log_L_LW, logM, logZ, log_age);
}

double stellar_log_L_FUV_total(double logM, double logZ, double log_age)
{
    return STBL_INTERP3D_LOG(StellarTbl.log_L_FUV_total, logM, logZ, log_age);
}

double stellar_log_L_bol(double logM, double logZ, double log_age)
{
    return STBL_INTERP3D_LOG(StellarTbl.log_L_bol, logM, logZ, log_age);
}

double stellar_log_R_cm(double logM, double logZ, double log_age)
{
    return STBL_INTERP3D_LOG(StellarTbl.logR_cm, logM, logZ, log_age);
}

double stellar_log_L_ion_tot(double logM, double logZ, double log_age)
{
    return STBL_INTERP3D_LOG(StellarTbl.log_L_ion_tot, logM, logZ, log_age);
}

double stellar_log_L_ion_H0(double logM, double logZ, double log_age)
{
    return STBL_INTERP3D_LOG(StellarTbl.log_L_ion_H0, logM, logZ, log_age);
}

double stellar_log_L_ion_He0(double logM, double logZ, double log_age)
{
    return STBL_INTERP3D_LOG(StellarTbl.log_L_ion_He0, logM, logZ, log_age);
}

double stellar_log_L_ion_He1(double logM, double logZ, double log_age)
{
    return STBL_INTERP3D_LOG(StellarTbl.log_L_ion_He1, logM, logZ, log_age);
}

double stellar_log_L_ion_He2(double logM, double logZ, double log_age)
{
    return STBL_INTERP3D_LOG(StellarTbl.log_L_ion_He2, logM, logZ, log_age);
}

double stellar_log_L_NUV(double logM, double logZ, double log_age)
{
    return STBL_INTERP3D_LOG(StellarTbl.log_L_NUV, logM, logZ, log_age);
}

double stellar_log_L_NUV_lo(double logM, double logZ, double log_age)
{
    return STBL_INTERP3D_LOG(StellarTbl.log_L_NUV_lo, logM, logZ, log_age);
}

double stellar_log_L_FUV_M1(double logM, double logZ, double log_age)
{
    return STBL_INTERP3D_LOG(StellarTbl.log_L_FUV_M1, logM, logZ, log_age);
}

double stellar_log_L_OPT_NIR(double logM, double logZ, double log_age)
{
    return STBL_INTERP3D_LOG(StellarTbl.log_L_OPT_NIR, logM, logZ, log_age);
}

/* --- Surface abundances --- */

double stellar_surface_abundance(double logM, double logZ, double log_age, int elem)
{
    if(!StellarTbl.surface_abundances || elem < 0 || elem >= STBL_NELEM) return 0;

    int iz, im; double fz, fm;
    stbl_idx_Z(logZ, &iz, &fz);
    stbl_idx_M(logM, &im, &fm);

    /* Per-corner age clamping: each (iz,im) corner has a different lifetime.
     * If the queried age exceeds a corner's lifetime, clamp to the last alive age
     * to avoid mixing live surface abundances with post-death zeros. */
    double corners[4]; /* [00, 01, 10, 11] = [(iz,im), (iz,im+1), (iz+1,im), (iz+1,im+1)] */
    int iz_c[4] = {iz, iz, iz+1, iz+1};
    int im_c[4] = {im, im+1, im, im+1};
#ifdef GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP
    const double log_lt_star = stbl_log_lifetime(logM, logZ);
#endif
    for(int c = 0; c < 4; c++) {
        double lt = StellarTbl.lifetime_yr[IDX2(iz_c[c], im_c[c])];
#ifdef GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP
        double la_c = stbl_corner_log_age(log_age, log_lt_star, iz_c[c], im_c[c]); /* same fraction of each grid star's life */
        double log_age_c = (lt > 0 && pow(10.0, la_c) > lt) ? log10(lt) : la_c;
#else
        double log_age_c = (lt > 0 && pow(10.0, log_age) > lt) ? log10(lt) : log_age;
#endif
        int ia_c; double fa_c;
        stbl_idx_age(log_age_c, &ia_c, &fa_c);
        double v0 = StellarTbl.surface_abundances[IDX4(iz_c[c], im_c[c], ia_c,   elem)];
        double v1 = StellarTbl.surface_abundances[IDX4(iz_c[c], im_c[c], ia_c+1, elem)];
        corners[c] = v0*(1-fa_c) + v1*fa_c;
    }

    double c0 = corners[0]*(1-fm) + corners[1]*fm;
    double c1 = corners[2]*(1-fm) + corners[3]*fm;
    return c0*(1-fz) + c1*fz;
}

/* --- Yields --- */

double stellar_type_ia_yield(int elem, double logZ)
{
    if(elem < 0 || elem >= STBL_NELEM) return 0;
    int iz; double fz;
    stbl_idx_Z(logZ, &iz, &fz);
    return StellarTbl.type_ia_yields[iz * STBL_NELEM + elem] * (1 - fz) + StellarTbl.type_ia_yields[(iz + 1) * STBL_NELEM + elem] * fz;
}

/* Sum of tabulated Ia yields [Msun] at logZ; yields are rescaled by M_WD / this so they sum to the ejecta mass. */
double stellar_type_ia_yield_total(double logZ)
{
    double s = 0; int k;
    for(k = 0; k < STBL_NELEM; k++) s += stellar_type_ia_yield(k, logZ);
    return s;
}

#ifdef GALSF_RESOLVEDISM_TYPE_IA
/* f_dead(t,Z): fraction of formed stellar mass (sampler Kroupa, IMFSampleMinMass..350 Msun)
 * in WD-remnant stars that have died by age t since birth. Normalises the per-WD Ia hazard. */
#define IA_FDEAD_NT 96
static double IaFdead[STBL_NZ][IA_FDEAD_NT];
static const double IaFdead_logt_min = 6.5, IaFdead_logt_max = 10.3; /* log10 yr */
static int IaFdead_ready = 0;

static double ia_kroupa_massweight(double M) { return (M < 0.5) ? 2.0 * pow(M, -0.3) : pow(M, -1.3); }

void stellar_ia_fdead_init(void)
{
    const int NM = 4000; int iz, it, im;
    double Mmin = DMAX(All.IMFSampleMinMass, 0.08), Mmax = 350.;
    double lmin = log10(Mmin), dl = (log10(Mmax) - lmin) / NM;
    for(iz = 0; iz < STBL_NZ; iz++) {
        double logZ = StellarTbl.log_Z[iz], wtot = 0;
        double *tdie = (double *)malloc(NM * sizeof(double)), *w = (double *)malloc(NM * sizeof(double));
        for(im = 0; im < NM; im++) {
            double lM = lmin + (im + 0.5) * dl, M = pow(10., lM);
            w[im] = ia_kroupa_massweight(M) * M * dl * log(10.); /* (M dN/dM) dM */
            wtot += w[im];
            tdie[im] = (stellar_remnant_type(lM, logZ) == REM_WD) ? stellar_t_PMS(lM, logZ) + stellar_lifetime(lM, logZ) : -1;
        }
        for(it = 0; it < IA_FDEAD_NT; it++) {
            double t = pow(10., IaFdead_logt_min + it * (IaFdead_logt_max - IaFdead_logt_min) / (IA_FDEAD_NT - 1)), wd = 0;
            for(im = 0; im < NM; im++) if(tdie[im] > 0 && tdie[im] <= t) wd += w[im];
            IaFdead[iz][it] = wd / wtot;
        }
        free(w); free(tdie);
    }
    IaFdead_ready = 1;
    if(ThisTask == 0) {
        int izs = STBL_NZ / 2; printf("STELLAR TABLES: Ia f_dead(t) at logZ=%.2f:", StellarTbl.log_Z[izs]);
        for(it = 0; it < IA_FDEAD_NT; it += 19) printf(" [logt=%.2f %.4f]", IaFdead_logt_min + it * (IaFdead_logt_max - IaFdead_logt_min) / (IA_FDEAD_NT - 1), IaFdead[izs][it]);
        printf("\n"); fflush(stdout);
    }
}

double stellar_ia_fdead(double t_yr, double logZ)
{
    if(!IaFdead_ready || t_yr <= 0) return 0;
    int iz; double fz; stbl_idx_Z(logZ, &iz, &fz);
    double x = (log10(t_yr) - IaFdead_logt_min) / (IaFdead_logt_max - IaFdead_logt_min) * (IA_FDEAD_NT - 1);
    x = DMAX(0, DMIN(x, IA_FDEAD_NT - 1));
    int it = (int)x; if(it > IA_FDEAD_NT - 2) it = IA_FDEAD_NT - 2; double ft = x - it;
    int iz1 = (iz < STBL_NZ - 1) ? iz + 1 : iz;
    return (1 - fz) * ((1 - ft) * IaFdead[iz][it] + ft * IaFdead[iz][it + 1]) + fz * ((1 - ft) * IaFdead[iz1][it] + ft * IaFdead[iz1][it + 1]);
}
#endif

/* Absolute element ejecta tables [Msun] — X_init baked in by table builder.
 * These are the runtime quantities for SN/AGB metal injection. */
double stellar_elem_ej_SN(double logM, double logZ, int elem)
{
    if(elem < 0 || elem >= STBL_NELEM) return 0;
    return interp2d_elem_rt_aware(StellarTbl.elem_ej_SN_mass, logM, logZ, elem);
}

double stellar_elem_ej_AGB(double logM, double logZ, int elem)
{
    if(elem < 0 || elem >= STBL_NELEM) return 0;
    return interp2d_elem_rt_aware(StellarTbl.elem_ej_AGB_mass, logM, logZ, elem);
}

/* Initial composition assumed by the yield table at this Z [linear in logZ] */
double stellar_X_init(double logZ, int elem)
{
    if(elem < 0 || elem >= STBL_NELEM) return 0;
    int iz; double fz;
    stbl_idx_Z(logZ, &iz, &fz);
    double v0 = StellarTbl.X_init[iz   * STBL_NELEM + elem];
    double v1 = StellarTbl.X_init[(iz+1) * STBL_NELEM + elem];
    return (1-fz)*v0 + fz*v1;
}

/* Cumulative wind ejecta of element `elem` [Msun] from birth up to log_age.
 * Per-corner age clamp at lifetime: cum stays at end-of-life value past death. */
double stellar_elem_ej_wind_cumulative(double logM, double logZ, double log_age, int elem)
{
    if(!StellarTbl.elem_ej_wind_cumulative || elem < 0 || elem >= STBL_NELEM) return 0;
    int iz, im; double fz, fm;
    stbl_idx_Z(logZ, &iz, &fz);
    stbl_idx_M(logM, &im, &fm);
    double corners[4];
    int iz_c[4] = {iz, iz, iz+1, iz+1};
    int im_c[4] = {im, im+1, im, im+1};
#ifdef GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP
    const double log_lt_star = stbl_log_lifetime(logM, logZ);
#endif
    for(int c = 0; c < 4; c++) {
#ifdef GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP
        double la_c = stbl_corner_log_age(log_age, log_lt_star, iz_c[c], im_c[c]); /* same fraction of each grid star's life */
#else
        double la_c = log_age;
#endif
        corners[c] = resolvedism_cum_wind_star(&StellarTbl.elem_ej_wind_cumulative[IDX4(iz_c[c], im_c[c], 0, elem)], STBL_NELEM,
                                               StellarTbl.log_age, STBL_NAGE, StellarTbl.lifetime_yr[IDX2(iz_c[c], im_c[c])],
                                               StellarTbl.elem_ej_wind_total[IDX2(iz_c[c], im_c[c]) * STBL_NELEM + elem], la_c);
    }
    double c0 = corners[0]*(1-fm) + corners[1]*fm;
    double c1 = corners[2]*(1-fm) + corners[3]*fm;
    return c0*(1-fz) + c1*fz;
}


#endif /* GALSF_RESOLVEDISM_STELLAR_TABLES */


/* Accessor for turbulent diffusion: returns the resolved ISM passive scalar
   (Dust or TracAbund) at global index k, or -1 if k is not ours.
   Resolvedism elements now live in Metallicity[NUM_METAL_SPECIES=27] (FIRE
   pattern), so they're handled by the legacy Metallicity diffusion loop and
   no longer need a passive-scalar slot. */
#if defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL) || defined(GALSF_RESOLVEDISM_DUST)
double return_resolvedism_species_for_diffusion(int i, int k)
{
    k -= NUM_METAL_SPECIES;
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    k -= (NUM_ISMDUSTCHEM_ELEMENTS + NUM_ISMDUSTCHEM_SOURCES + NUM_ISMDUSTCHEM_SPECIES);
#endif
    if(k < 0) return -1;
#if defined(GALSF_RESOLVEDISM_DUST)
    if(k < NUM_RESOLVEDISM_DUST) return CellP[i].Dust[k];
    k -= NUM_RESOLVEDISM_DUST;
#endif
#if defined(SGCHEM) && defined(TURB_DIFF_METALS)
    if(k < TRAC_NUM) {
        /* Return mass fraction (not abundance ratio) to match input packing.
           X_k = (n_k/n_H) * A_k * X_H.  Network 5: H2=2, H+=1, CO=28 */
        static const double trac_molwt[TRAC_NUM] = {2.0, 1.0, 28.0};
        double X_H = DMAX(P[i].Metallicity[MET_OF(ELEM_H)], 1e-10);  /* H at Met[1] */
        return CellP[i].TracAbund[k] * trac_molwt[k] * X_H;
    }
#endif
    return -1;
}
#endif
