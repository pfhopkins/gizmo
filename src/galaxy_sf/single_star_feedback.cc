/* Copyright (c) 2026 Ulrich Steinwandel
   Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
#include <mpi.h>
#include <stdio.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "single_star_record.h"
#include "stellar_evolution_tables.h"

/* Deaths of IMF-sampled single stars (single_star_record.h), timed by the stellar-evolution tables: a star dies at its first
 * step past pre-main-sequence time + table lifetime at its drawn mass and birth metallicity. The table remnant type gives the
 * class: white dwarf = AGB death, every other type = supernova (failed ones included). The death sets the star's event bit
 * and writes one row to single_star_events.txt. No ejecta, energy or remnant mass yet: the star keeps its mass. */

#if defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM) && defined(GALSF_FB_MECHANICAL)

enum single_star_event_kind {SSE_NONE = 0, SSE_SN = 1, SSE_AGB = 2};

/* event rows: time ID kind remnant_type M_drawn M_trigger */
#define SSFB_LOG_COLS 6
static std::vector<double> ssfb_rows;
static FILE *FdSingleStarEvents = NULL;

/* time since birth [yr]; evaluate_stellar_age_Gyr is never below 1e4 yr */
static inline double single_star_age_yr(int i) {return DMAX(evaluate_time_since_t_initial_in_Gyr(P[i].StellarAge), 0.) * 1.e9;}

/* single-star branch of mechanical_fb_calculate_eventrates (called from a threaded loop): the death of star i, if due */
double single_star_eventrates(int i, double dt)
{
    (void) dt;
    const int s = single_star_slot(P[i].StarIdx);
    P[i].SNe_ThisTimeStep = 0;
    if(SingleStars.event_bits[s]) {return 0;} /* dead */
    const double logM = log10(SingleStars.M_drawn[s]), logZ = log10(DMAX(SingleStars.Z_birth[s], 1e-10));
    if(single_star_age_yr(i) <= stellar_t_PMS(logM, logZ) + stellar_lifetime(logM, logZ)) {return 0;}
    const int remnant_type = stellar_remnant_type(logM, logZ), kind = (remnant_type == REM_WD) ? SSE_AGB : SSE_SN;
    SingleStars.event_bits[s] |= (kind == SSE_AGB) ? SINGLE_STAR_EVENT_AGB_DONE : SINGLE_STAR_EVENT_SN_DONE;
    const double row[SSFB_LOG_COLS] = {All.Time, (double)P[i].ID, (double)kind, (double)remnant_type, SingleStars.M_drawn[s], P[i].Mass * UNIT_MASS_IN_SOLAR};
#ifdef _OPENMP
#pragma omp critical(single_star_event_rows)
#endif
    ssfb_rows.insert(ssfb_rows.end(), row, row + SSFB_LOG_COLS);
    return 0;
}

/* event rows this rank holds */
int single_star_events_pending_local(void) {return (int)(ssfb_rows.size() / SSFB_LOG_COLS);}

/* collective, only on a step on which some rank holds rows: rank 0 writes them, in order of ID */
void single_star_events_flush(void)
{
    int n = (int) ssfb_rows.size(), tot = 0;
    std::vector<int> counts(NTask), displs(NTask);
    MPI_Gather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(ThisTask == 0) {for(int t = 0; t < NTask; t++) {displs[t] = tot; tot += counts[t];}}
    std::vector<double> all(tot > 0 ? tot : 1);
    MPI_Gatherv(ssfb_rows.data(), n, MPI_DOUBLE, all.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    ssfb_rows.clear();
    if(ThisTask != 0 || tot == 0) {return;}
    if(!FdSingleStarEvents) {
        char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE];
        snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s%s", All.OutputDir, "single_star_events.txt");
        FdSingleStarEvents = fopen(buf, (RestartFlag == 0) ? "w" : "a");
        if(FdSingleStarEvents && RestartFlag == 0) {fprintf(FdSingleStarEvents, "# time ID kind(1=SN,2=AGB) remnant_type M_drawn[Msun] M_trigger[Msun]\n");}
    }
    if(!FdSingleStarEvents) {return;}
    const int n_rows = tot / SSFB_LOG_COLS;
    std::vector<int> order(n_rows); for(int r = 0; r < n_rows; r++) {order[r] = r;}
    std::sort(order.begin(), order.end(), [&](int a, int b) {return all[SSFB_LOG_COLS * a + 1] < all[SSFB_LOG_COLS * b + 1];});
    for(int r : order) {
        const double *x = &all[SSFB_LOG_COLS * r];
        fprintf(FdSingleStarEvents, "%.16g %llu %d %d %.17g %.17g\n", x[0], (unsigned long long)x[1], (int)x[2], (int)x[3], x[4], x[5]);
    }
    fflush(FdSingleStarEvents);
}

#endif
