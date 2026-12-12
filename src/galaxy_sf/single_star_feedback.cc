/* Copyright (c) 2026 Ulrich Steinwandel
   Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
#include <mpi.h>
#include <stdio.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <new>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "single_star_record.h"
#include "stellar_evolution_tables.h"

/* Deaths of IMF-sampled single stars (single_star_record.h), timed by the stellar-evolution tables: a star dies at its first
 * step past pre-main-sequence time + table lifetime at its drawn mass and birth metallicity. The table remnant type gives the
 * class: white dwarf = AGB death, every other type = supernova (failed ones included). The death sets the star's state and
 * writes one row to single_star_events.txt in the same step. No ejecta, energy or remnant mass yet: the star keeps its mass. */

#if defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM) && defined(GALSF_FB_MECHANICAL)

/* one death; the identity as in single_star_births.txt */
struct ssfb_row {double time, M_drawn, M_death; unsigned long long id, child; int generation, kind, remnant_type;};
static std::vector<ssfb_row> ssfb_rows;
static int ssfb_stop = 0; /* this rank asks for a stop: 1 bad table value, 2 no memory for a row */
static FILE *FdSingleStarEvents = NULL;

/* rank 0, with the other log files */
void single_star_events_open(void)
{
    char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE];
    snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s%s", All.OutputDir, "single_star_events.txt");
    if(!(FdSingleStarEvents = fopen(buf, (RestartFlag == 0) ? "w" : "a"))) {printf("error in opening file '%s'\n", buf); endrun(1);}
    fseek(FdSingleStarEvents, 0, SEEK_END);
    if(ftell(FdSingleStarEvents) == 0) {fprintf(FdSingleStarEvents, "# time ID child generation kind(1=SN,2=AGB) remnant_type M_drawn[Msun] M_particle_at_death[Msun]\n"); fflush(FdSingleStarEvents);}
}

/* time since birth [yr], without the floor of evaluate_stellar_age_Gyr */
static inline double single_star_age_yr(int i) {return DMAX(evaluate_time_since_t_initial_in_Gyr(P[i].StellarAge), 0.) * 1.e9;}

/* single-star branch of mechanical_fb_calculate_eventrates (called from a threaded loop): the death of star i, if due */
double single_star_eventrates(int i, double dt)
{
    (void) dt;
    const int s = single_star_slot(P[i].StarIdx);
    if(SingleStars.event_bits[s]) {return 0;} /* dead */
    const double logM = log10(SingleStars.M_drawn[s]), logZ = log10(DMAX(SingleStars.Z_birth[s], 1e-10));
    const double t_pms = stellar_t_PMS(logM, logZ), t_life = stellar_lifetime(logM, logZ);
    if(!(t_life > 0) || !isfinite(t_pms + t_life)) { /* not a death */
#ifdef _OPENMP
#pragma omp critical(single_star_event_rows)
#endif
        {if(!ssfb_stop) {printf("single star ID=%llu child=%llu generation=%d (M_drawn=%g Msun, Z_birth=%g): table lifetime %g yr, pre-main sequence %g yr\n", (unsigned long long)P[i].ID, (unsigned long long)P[i].ID_child_number, (int)P[i].ID_generation, SingleStars.M_drawn[s], SingleStars.Z_birth[s], t_life, t_pms);}
         ssfb_stop = 1;}
        return 0;
    }
    if(single_star_age_yr(i) <= t_pms + t_life) {return 0;}
    const int remnant_type = stellar_remnant_type(logM, logZ);
    SingleStars.event_bits[s] = (remnant_type == REM_WD) ? SINGLE_STAR_EVENT_AGB_DONE : SINGLE_STAR_EVENT_SN_DONE;
    const ssfb_row row = {All.Time, SingleStars.M_drawn[s], P[i].Mass * UNIT_MASS_IN_SOLAR, (unsigned long long)P[i].ID, (unsigned long long)P[i].ID_child_number, (int)P[i].ID_generation, (int)SingleStars.event_bits[s], remnant_type};
#ifdef _OPENMP
#pragma omp critical(single_star_event_rows)
#endif
    {try {ssfb_rows.push_back(row);} catch(const std::bad_alloc &) {ssfb_stop = 2;}}
    return 0;
}

/* collective, only on a step on which some rank holds rows: rank 0 writes them, in order of identity */
static void single_star_events_flush(void)
{
    int n = (int)(ssfb_rows.size() * sizeof(ssfb_row)), tot = 0;
    std::vector<int> counts(NTask), displs(NTask);
    MPI_Gather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(ThisTask == 0) {for(int t = 0; t < NTask; t++) {displs[t] = tot; tot += counts[t];}}
    std::vector<ssfb_row> all(tot / sizeof(ssfb_row) + 1);
    MPI_Gatherv(ssfb_rows.data(), n, MPI_BYTE, all.data(), counts.data(), displs.data(), MPI_BYTE, 0, MPI_COMM_WORLD);
    ssfb_rows.clear();
    if(ThisTask != 0) {return;}
    all.resize(tot / sizeof(ssfb_row));
    std::sort(all.begin(), all.end(), [](const ssfb_row &a, const ssfb_row &b) {return (a.id != b.id) ? a.id < b.id : (a.child != b.child) ? a.child < b.child : a.generation < b.generation;});
    for(const ssfb_row &x : all) {fprintf(FdSingleStarEvents, "%.16g %llu %llu %d %d %d %.17g %.17g\n", x.time, x.id, x.child, x.generation, x.kind, x.remnant_type, x.M_drawn, x.M_death);}
    fflush(FdSingleStarEvents);
}

/* the reduction of determine_where_SNe_occur (six log sums to rank 0), carrying the number of death rows and a stop request */
void single_star_deaths_reduce(const double *loc_diag, double *glob_diag)
{
    double loc[8], glob[8];
    for(int k = 0; k < 6; k++) {loc[k] = loc_diag[k];}
    loc[6] = (double) ssfb_rows.size(); loc[7] = (double) ssfb_stop;
    MPI_Allreduce(loc, glob, 8, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    for(int k = 0; k < 6; k++) {glob_diag[k] = glob[k];}
    if(glob[6] > 0) {single_star_events_flush();}
    if(glob[7] > 0) {
        if(ssfb_stop) {gizmo_request_controlled_stop(1, "single star: table lifetime not positive and finite, or no memory for a death row", __FILE__, __LINE__, __func__);}
        gizmo_exit_bad_stop_if_requested("single_star_deaths");
    }
}

#endif
