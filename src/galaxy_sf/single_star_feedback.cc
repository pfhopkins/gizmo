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
 * class: white dwarf = AGB death, every other type = supernova (failed ones included). A supernova is a source of the mechanical
 * feedback loop (mode 0) with the table ejecta of its mass at death and 1e51 erg (0 for failed supernovae and direct collapse);
 * when the ejecta have left, the star is the table remnant, its state is set and one row goes to single_star_events.txt in the
 * same step. A supernova that found no gas stays pending. AGB deaths set the state and write the row, without ejecta yet. */

#if defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM) && defined(GALSF_FB_MECHANICAL)

/* one death; the identity as in single_star_births.txt; x = M_ejecta, M_remnant [Msun], E [erg], M_Z_ejecta, mass residual [Msun], steps without deposit */
struct ssfb_row {double time, M_drawn, M_death, x[6]; unsigned long long id, child; int generation, kind, remnant_type;};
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
    if(ftell(FdSingleStarEvents) == 0) {fprintf(FdSingleStarEvents, "# time ID child generation kind(1=SN,2=AGB) remnant_type M_drawn[Msun] M_particle_at_death[Msun] M_ejecta[Msun] M_remnant[Msun] E[erg] M_Z_ejecta[Msun] mass_residual[Msun] no_deposit_steps\n"); fflush(FdSingleStarEvents);}
}

/* the row of star i's death (callers in a threaded loop hold the lock) */
static void single_star_row(int i, int s, int remnant_type, double M_death, const double *x)
{
    ssfb_row row = {All.Time, SingleStars.M_drawn[s], M_death, {x[0], x[1], x[2], x[3], x[4], x[5]}, (unsigned long long)P[i].ID, (unsigned long long)P[i].ID_child_number, (int)P[i].ID_generation, (int)SingleStars.event_bits[s], remnant_type};
    try {ssfb_rows.push_back(row);} catch(const std::bad_alloc &) {ssfb_stop = 2;}
}

/* time since birth [yr], without the floor of evaluate_stellar_age_Gyr */
static inline double single_star_age_yr(int i) {return DMAX(evaluate_time_since_t_initial_in_Gyr(P[i].StellarAge), 0.) * 1.e9;}

/* table element of the species slots 1..10 (slot 0 = all metals C..Zn; H implicit) */
static const int single_star_species_slot_elem[11] = {-1, ELEM_He, ELEM_C, ELEM_N, ELEM_O, ELEM_Ne, ELEM_Mg, ELEM_Si, ELEM_S, ELEM_Ca, ELEM_Fe};

struct single_star_event {
    int remnant_type;
    double M_death, M_rem, Mej, E; /* [Msun], [Msun], [Msun], [erg] */
    double y[STBL_NELEM];          /* element ejecta [Msun], sum = Mej */
};

/* the supernova of star i, from its record and the tables */
static void single_star_event_of(int i, struct single_star_event *ev)
{
    const int s = single_star_slot(P[i].StarIdx);
    const double logM = log10(SingleStars.M_drawn[s]), logZ = log10(DMAX(SingleStars.Z_birth[s], 1e-10));
    ev->remnant_type = stellar_remnant_type(logM, logZ);
    ev->M_death = SingleStars.M_at_SN_trigger[s] * UNIT_MASS_IN_SOLAR;
    ev->E = (ev->remnant_type == REM_FSN || ev->remnant_type == REM_DBH) ? 0 : 1.e51;
    ev->M_rem = stellar_death_ejecta(logM, logZ, ev->M_death, ev->y);
    ev->Mej = 0; for(int k = 0; k < STBL_NELEM; k++) {ev->Mej += ev->y[k];}
}

/* single-star branch of particle2in_addFB_fromstars: ejecta mass, speed and yields of the star's supernova */
void single_star_particle2in(struct addFB_evaluate_data_in_ *in, int i, int fb_loop_iteration)
{
    in->Msne = 0; in->SNe_v_ejecta = 0;
    if(fb_loop_iteration != 0 || P[i].SNe_ThisTimeStep <= 0) {return;}
    struct single_star_event ev; single_star_event_of(i, &ev);
    if(ev.Mej <= 0) {return;}
    in->Msne = ev.Mej / UNIT_MASS_IN_SOLAR;
    in->SNe_v_ejecta = sqrt(2. * (ev.E / UNIT_ENERGY_IN_CGS) / in->Msne);
#ifdef METALS
    double z = 0; for(int k = ELEM_C; k < STBL_NELEM; k++) {z += ev.y[k];}
    for(int k = 0; k < NUM_METAL_SPECIES; k++) {in->yields[k] = 0;} /* other slots are only diluted */
    in->yields[0] = z / ev.Mej;
#if (NUM_LIVE_SPECIES_FOR_COOLTABLES >= 10)
    for(int k = 1; k <= 10; k++) {in->yields[k] = ev.y[single_star_species_slot_elem[k]] / ev.Mej;}
#endif
#endif
}

/* single-star branch of mechanical_fb_calculate_eventrates (called from a threaded loop): the death of star i, if due */
double single_star_eventrates(int i, double dt)
{
    (void) dt;
    const int s = single_star_slot(P[i].StarIdx);
    if(SingleStars.event_bits[s]) {return 0;} /* dead */
    if(SingleStars.M_at_SN_trigger[s] > 0) {P[i].SNe_ThisTimeStep = 1; return 1;} /* a supernova whose ejecta have not left yet */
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
    if(remnant_type != REM_WD) {SingleStars.M_at_SN_trigger[s] = P[i].Mass; P[i].SNe_ThisTimeStep = 1; return 1;} /* supernova: a source this step */
    SingleStars.event_bits[s] = SINGLE_STAR_EVENT_AGB_DONE;
    const double M = P[i].Mass * UNIT_MASS_IN_SOLAR, x[6] = {0, M, 0, 0, 0, 0};
#ifdef _OPENMP
#pragma omp critical(single_star_event_rows)
#endif
    single_star_row(i, s, remnant_type, M, x);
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
    for(const ssfb_row &x : all) {fprintf(FdSingleStarEvents, "%.16g %llu %llu %d %d %d %.17g %.17g %.17g %.17g %.6e %.17g %.6e %d\n", x.time, x.id, x.child, x.generation, x.kind, x.remnant_type, x.M_drawn, x.M_death, x.x[0], x.x[1], x.x[2], x.x[3], x.x[4], (int)x.x[5]);}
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

static std::vector<double> ssfb_mass_before; /* masses of the step's sources before the loop */

/* before the feedback loop */
void single_star_feedback_prepare(const int *list, int n)
{
    ssfb_mass_before.resize(n > 0 ? n : 1);
    for(int a = 0; a < n; a++) {ssfb_mass_before[a] = P[list[a]].Mass;}
}

/* after the feedback loop (collective): a supernova whose ejecta left is the table remnant; one that found no gas stays pending */
void single_star_feedback_finalize(const int *list, int n)
{
    for(int a = 0; a < n; a++) {
        const int i = list[a];
        if(P[i].StarIdx <= 0 || P[i].SNe_ThisTimeStep <= 0) {continue;}
        const int s = single_star_slot(P[i].StarIdx);
        struct single_star_event ev; single_star_event_of(i, &ev);
        if(ev.Mej > 0 && P[i].Mass >= ssfb_mass_before[a]) { /* nothing coupled: again on the next step */
            if(SingleStars.no_deposit_count[s] < UINT16_MAX) {SingleStars.no_deposit_count[s]++;}
            continue;
        }
        double z = 0; for(int k = ELEM_C; k < STBL_NELEM; k++) {z += ev.y[k];}
        const double x[6] = {ev.Mej, ev.M_rem, (ev.Mej > 0) ? ev.E : 0., z, P[i].Mass * UNIT_MASS_IN_SOLAR - ev.M_rem, (double)SingleStars.no_deposit_count[s]};
        P[i].Mass = ev.M_rem / UNIT_MASS_IN_SOLAR; /* exactly the table remnant (0: pair instability) */
        SingleStars.event_bits[s] = SINGLE_STAR_EVENT_SN_DONE; SingleStars.M_at_SN_trigger[s] = 0; SingleStars.no_deposit_count[s] = 0;
        P[i].SNe_ThisTimeStep = 0;
        single_star_row(i, s, ev.remnant_type, ev.M_death, x);
    }
    int n_rows = (int) ssfb_rows.size(), n_any = 0;
    MPI_Allreduce(&n_rows, &n_any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(n_any > 0) {single_star_events_flush();}
}

#endif
