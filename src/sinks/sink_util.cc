#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <algorithm>
#include <cstddef>
#include <vector>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_control.h"
#include "../system/gpu_particles_arena.h"
#include "../mesh/kernel.h"
#define GRAVTREE_SOURCE_HOST_OWNER_TU  /* expose the source-helper core bodies (host-inline) for the wrappers below */
#include "sink_functions.h"
#undef GRAVTREE_SOURCE_HOST_OWNER_TU

/*! \file sink_util.c
 *  \brief util routines for memory (de)allocation and array setting for sink particles
 */
/*
* This file is largely written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
* see notes in sink.c for details on code history.
*/

#ifdef SINK_PARTICLES // top-level flag [needs to be here to prevent compiler breaking when this is not active] //

struct SinkCohortRow {int particle, row;};
static SinkCohortRow *sink_cohort_lookup = nullptr;

static void sink_build_cohort_lookup()
{
    if(N_active_loc_Sink <= 1) {return;}
    sink_cohort_lookup = static_cast<SinkCohortRow *>(
        mymalloc("sink_cohort_lookup", size_t(N_active_loc_Sink) * sizeof(SinkCohortRow)));
    for(int row = 0; row < N_active_loc_Sink; ++row) {
        sink_cohort_lookup[row] = {static_cast<int>(SinkTempInfo[row].index), row};
    }
    std::sort(sink_cohort_lookup, sink_cohort_lookup + N_active_loc_Sink,
              [](const SinkCohortRow &a, const SinkCohortRow &b) {return a.particle < b.particle;});
}

/* function for allocating temp BH data struc needed for feedback routines*/
void sink_start(void)
{
    /* W60/W66B quiet-step admission: TimeBinCountSink[b] tracks exact local Type-5
     * occupancy across all rebuild/timestep/wakeup/SF/FOF/merge_split writers. When no
     * active timebin holds a Type-5 particle, certify zero local sinks with zero GPU
     * launches, allocations, fences, or host active-list materialization, while still
     * allocating the writable 1-row SinkTempInfo spare sentinel. */
    long long active_sinks_est = 0;
    for(int b = 0; b < TIMEBINS; ++b) {
        if(TimeBinActive[b]) {active_sinks_est += TimeBinCountSink[b];}
    }
    if(active_sinks_est == 0 && !gizmo_controlled_stop_local_reason()) {
        N_active_loc_Sink = 0;
        SinkTempInfo = (struct sink_temp_particle_data *) mymalloc("SinkTempInfo", sizeof(struct sink_temp_particle_data));
        memset(&SinkTempInfo[0], 0, sizeof(struct sink_temp_particle_data));
        sink_build_cohort_lookup();
        return;
    }

    {
        const int *bucket_sinks = nullptr;
        int bucket_n = 0;
        if(step_borrow_active_sinks(bucket_sinks, bucket_n)) {
            if(bucket_n > 0) {
                gpu_finish_second_halfstep_kick();
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
                selfshield_finish_async();
#endif
                particle_arena::wait_host_ready(
                    particle_arena::fields(particle_arena::FG_GEOM)
                    | particle_arena::fields(particle_arena::FG_HYDRO_PRIM)
                    | particle_arena::fields(particle_arena::FG_SINK)
                    | particle_arena::fields(particle_arena::FG_TIMEBIN),
                    "sink_start_bucket");
            }
            int sel_n = 0;
            for(int k = 0; k < bucket_n; ++k) {
                if(sink_isactive(bucket_sinks[k]) != 0) {++sel_n;}
            }
            N_active_loc_Sink = sel_n;
            SinkTempInfo = (struct sink_temp_particle_data *) mymalloc("SinkTempInfo", (N_active_loc_Sink+1) * sizeof(struct sink_temp_particle_data));
            memset( &SinkTempInfo[0], 0, (N_active_loc_Sink+1) * sizeof(struct sink_temp_particle_data) );
            int out = 0;
            for(int k = 0; k < bucket_n; ++k) {
                if(sink_isactive(bucket_sinks[k]) != 0) {SinkTempInfo[out++].index = bucket_sinks[k];}
            }
            sink_build_cohort_lookup();
            return;
        }
    }

    StepActiveDeviceView sink_active;
    const bool sink_resident = step_borrow_active_device(sink_active);
    if(!sink_resident) {step_materialize_active();}
    long n_act = sink_resident ? (long)sink_active.count : (long)ActiveParticleList.size();
    const int *act = sink_resident ? NULL : ActiveParticleList.data();
    int *gpu_sinks = NULL;
    int gpu_n_sinks = 0;
    const int used_gpu = (n_act > 0 && n_act <= (long)INT_MAX
                          && gizmo_gpu_filter_active_sinks(act, (int)n_act, &gpu_sinks, &gpu_n_sinks)) ? 1 : 0;
    if(used_gpu)
    {
        N_active_loc_Sink = gpu_n_sinks;
        SinkTempInfo = (struct sink_temp_particle_data *) mymalloc("SinkTempInfo", (N_active_loc_Sink+1) * sizeof(struct sink_temp_particle_data));
        memset( &SinkTempInfo[0], 0, (N_active_loc_Sink+1) * sizeof(struct sink_temp_particle_data) );
        for(int out = 0; out < N_active_loc_Sink; out++) {SinkTempInfo[out].index = gpu_sinks[out];}
        free(gpu_sinks);
        sink_build_cohort_lookup();
        return;
    }

    if(sink_resident) {
        step_materialize_active();
        act = ActiveParticleList.data();
        n_act = (long)ActiveParticleList.size();
    }
    if(gizmo_controlled_stop_local_reason()) {n_act = 0;}
    auto is_act_sink = [act](long k) { return sink_isactive(act[k]) != 0; };
    GizmoOrderedSelection sel;
    N_active_loc_Sink = (int) sel.count(n_act, HOST_THREAD_BOOKKEEPING, is_act_sink);

    /* allocate the sink temp struct, plus one spare row past the active ones: sink_tempinfo_index() routes a sink
       holding a stale index there, so no active sink's row is touched before the run stops */
    SinkTempInfo = (struct sink_temp_particle_data *) mymalloc("SinkTempInfo", (N_active_loc_Sink+1) * sizeof(struct sink_temp_particle_data));

    memset( &SinkTempInfo[0], 0, (N_active_loc_Sink+1) * sizeof(struct sink_temp_particle_data) );

    if(N_active_loc_Sink > 0)
    {
        sel.fill(is_act_sink, [act](long k, long out) {
            SinkTempInfo[out].index = act[k];
            return false;
        });
    }
    sink_build_cohort_lookup();

    /* all future loops can now take the following form:
     for(i=0; i<N_active_loc_Sink; i++)
     {
     i_old = SinkTempInfo[i].index;
     ...
     }
     */

}

/* The environment passes share the cohort already admitted by sink_accretion.
 * Feed reuses the same cohort (sink_properties_loop never invalidates Type,
 * KernelRadius, positive Mass, TimeBin>=0, or do_gas_search_this_timestep).
 * Swallow reuses the cohort with zero host P[] reads whenever sink_feed claimed
 * no local Type-5 sink (and the dirty tracker did not overflow), otherwise
 * re-checks P[i].SwallowID == 0 exactly. */
bool sink_build_active_list(SinkStage stage, int **list_out,
                            int *num_local_active_out, const char *malloc_label)
{
    int *active = static_cast<int *>(mymalloc(malloc_label, size_t(std::max(1, N_active_loc_Sink)) * sizeof(int)));
    int count = 0;
    const bool environment = stage == SinkStage::Environment || stage == SinkStage::EnvironmentSecond;
    const bool stopped = (gizmo_controlled_stop_local_reason() != NULL);
    const bool fast_cohort_reuse = environment
        || (stage == SinkStage::Feed && !stopped)
        || (stage == SinkStage::Swallow && !stopped && !sink_feed_swallow_tracker_type5_or_overflow());
    const bool inspect_host_rows = !fast_cohort_reuse && !stopped;
    if(fast_cohort_reuse || inspect_host_rows) {
        for(int t = 0; t < N_active_loc_Sink; t++) {
            const int i = (int) SinkTempInfo[t].index;
            if(fast_cohort_reuse || sink_stage_source_active(stage, P[i])) {active[count++] = i;}
        }
    }
    int stage_global = 1;
    if(!environment) {
        int stage_local = stopped ? 2 : (count > 0);
        MPI_Allreduce(&stage_local, &stage_global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(stage_global == 2) {gizmo_exit_bad_stop_if_requested("sink:after_stage_selection");}
    }
    *num_local_active_out = count;
#ifdef OTH_P0_SCOREBOARD
    struct StageCalls {
        unsigned long long calls, cohort, selected, host_rows, votes;
    };
    static StageCalls stats[4]{};
    StageCalls &c = stats[static_cast<int>(stage)];
    ++c.calls;
    c.cohort += N_active_loc_Sink;
    c.selected += count;
    if(inspect_host_rows) {c.host_rows += N_active_loc_Sink;}
    c.votes += !environment;
    if((c.calls == 1 && ThisTask == 0) || c.calls % 512 == 0) {
        printf("[SINK_STAGE_SOURCES] rank=%d step=%lld stage=%s calls=%llu cohort=%llu selected=%llu host_rows=%llu votes=%llu\n",
               ThisTask, (long long)All.NumCurrentTiStep, malloc_label, c.calls, c.cohort, c.selected,
               c.host_rows, c.votes);
    }
#endif
    if(stage_global != 1) {
        myfree(active);
        *list_out = nullptr;
        return false;
    }
    *list_out = active;
    return true;
}

/* The temporary mapping stays in host memory alongside the temporary sink rows.
 * An unset index takes the spare row and requests STOP before any active row is touched. */
int sink_tempinfo_index(int i, const char *caller)
{
    if(sink_cohort_lookup) {
        const SinkCohortRow *end = sink_cohort_lookup + N_active_loc_Sink;
        const auto *entry = std::lower_bound(static_cast<const SinkCohortRow *>(sink_cohort_lookup), end, i,
            [](const SinkCohortRow &row, int particle) {return row.particle < particle;});
        if(entry != end && entry->particle == i) {return entry->row;}
    } else if(N_active_loc_Sink == 1 && SinkTempInfo[0].index == (MyIDType)i) {
        return 0;
    }
    printf("%s: task %d sink slot %d is outside this step's %d-row sink cohort\n",
           caller, ThisTask, i, N_active_loc_Sink);
    endrun(787201);
    return N_active_loc_Sink;
}


/* Collective 4-double summary reduction + FdSinks logging/flushing. Preserves exact
 * MPI_Reduce summation order and output cadence. */
static bool g_sink_summary_cache_valid = false;
static long long g_sink_summary_cache_tot_sinks = -1;
static double g_sink_summary_cache_glob[4] = {0.0, 0.0, 0.0, 0.0};

void sink_invalidate_summary_cache(void)
{
    g_sink_summary_cache_valid = false;
}

/* Rank-uniform quiet-step cache elides the 4-double MPI_Reduce when no sink was active
 * and no sink count/timebin/reconstruct invalidation occurred since the last fresh reduce.
 * Per-rank fflush calls are preserved for crash-time log consistency. */
void sink_write_summary_log(bool quiet_no_active_sinks)
{
#ifndef OUTPUT_ADDITIONAL_RUNINFO
    if(All.HighestActiveTimeBin == All.HighestOccupiedTimeBin)
#endif
    {
        double total_mass_holes = 0, total_mass_real = 0, total_mdot = 0, total_mdoteddington = 0;
        const bool is_top_bin = (All.HighestActiveTimeBin == All.HighestOccupiedTimeBin);
        const bool use_cache = quiet_no_active_sinks && !is_top_bin
                            && g_sink_summary_cache_valid
                            && (g_sink_summary_cache_tot_sinks == (long long)All.TotSinks);
        if(use_cache)
        {
            total_mass_holes    = g_sink_summary_cache_glob[0];
            total_mass_real     = g_sink_summary_cache_glob[1];
            total_mdot          = g_sink_summary_cache_glob[2];
            total_mdoteddington = g_sink_summary_cache_glob[3];
        }
        else
        {
            int bin;
            double mdot = 0, mass_holes = 0, mass_real = 0, medd = 0;
            /* sum up numbers to print for summary of the sink step  */
            for(bin = 0; bin < TIMEBINS; bin++)
            {
                if(TimeBinCount[bin])
                {
                    mass_holes += TimeBin_Sink_mass[bin];
                    mass_real += TimeBin_Sink_dynamicalmass[bin];
                    mdot += TimeBin_Sink_Mdot[bin];
                    medd += TimeBin_Sink_Medd[bin];
                }
            }
            double loc_sink[4] = {mass_holes, mass_real, mdot, medd};
            double glob_sink[4] = {0, 0, 0, 0};
            MPI_Reduce(loc_sink, glob_sink, 4, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            total_mass_holes = glob_sink[0];
            total_mass_real = glob_sink[1];
            total_mdot = glob_sink[2];
            total_mdoteddington = glob_sink[3];
            if(quiet_no_active_sinks)
            {
                for(int k = 0; k < 4; ++k) {g_sink_summary_cache_glob[k] = glob_sink[k];}
                g_sink_summary_cache_tot_sinks = (long long)All.TotSinks;
                g_sink_summary_cache_valid = true;
            }
        }
        if((ThisTask == 0) && (total_mdot > 0) && (total_mass_real > 0))
        {
            /* convert to solar masses per yr */
            double mdot_in_msun_per_year = total_mdot * UNIT_MASS_IN_SOLAR/UNIT_TIME_IN_YR;
            total_mdoteddington *= 1.0 / (sink_eddington_mdot(1) * All.TotSinks);
            fprintf(FdSinks, "%.16g %d %g %g %g %g %g\n", All.Time, All.TotSinks, total_mass_holes, total_mdot, mdot_in_msun_per_year, total_mass_real, total_mdoteddington);
        }
        if(ThisTask == 0) {fflush(FdSinks);}
#ifdef OUTPUT_SINK_ACCRETION_HIST
        fflush(FdSinkSwallowDetails);
#endif
#ifdef OUTPUT_SINK_FORMATION_PROPS
        fflush(FdSinkFormationDetails);
#endif
#if defined(OUTPUT_ADDITIONAL_RUNINFO) || defined(SINK_OUTPUT_MOREINFO)
        fflush(FdSinksDetails);
#ifdef SINK_OUTPUT_MOREINFO
        fflush(FdSinkMergerDetails);
#ifdef SINK_WIND_KICK
        fflush(FdSinkWindDetails);
#endif
#endif
#endif
    }
}

/* function for freeing temp BH data struc needed for feedback routines*/
void sink_end(bool quiet_no_active_sinks)
{
    sink_write_summary_log(quiet_no_active_sinks);
    if(sink_cohort_lookup) {
        myfree(sink_cohort_lookup);
        sink_cohort_lookup = nullptr;
    }
    myfree(SinkTempInfo);
    SinkTempInfo = nullptr;
    N_active_loc_Sink = 0;
}


/* Bodies of the four accretion-luminosity helpers below live in
 * sink_functions.h (single source for host + device); these are the host
 * external wrappers. */

/* return the eddington accretion-rate = L_edd/(epsilon_r*c*c) - for a variable radiative efficiency, this scales off of the 'canonical' value given as the constant in the parameterfile, per usual convention in the literature */
double sink_eddington_mdot(double sink_mass)
{
    return sink_eddington_mdot_core(sink_mass);
}


/* return the bh luminosity given some accretion rate and mass (allows for non-standard models: radiatively inefficient flows, stellar sinks, etc) */
double sink_lum_bol(double mdot, double mass, long pindex)
{
    return sink_lum_bol_core(mdot, mass, pindex, P);
}


/* return the bh radiative efficiency - allows for models with dynamical or accretion-dependent radiative efficiencies */
double evaluate_sink_radiative_efficiency(double mdot, double mass, long pindex)
{
    return evaluate_sink_radiative_efficiency_core(mdot, mass, pindex);
}


/* return the bh cosmic ray acceleration efficiency - allows for models with dynamical or accretion-dependent cosmic ray efficiencies */
#ifdef SINK_RIAF_SUBEDDINGTON_MODEL
double evaluate_sink_jet_efficiency(double mdot, double mass)
{
    return evaluate_sink_jet_efficiency_core(mdot, mass);
}
#endif

double evaluate_sink_cosmicray_efficiency(double mdot, double mass, long pindex)
{
    return evaluate_sink_cosmicray_efficiency_core(mdot, mass, pindex);
}


void sink_properties_loop(void) /* Note, normalize_temp_info_struct is now done at the end of sink_environment_loop(), so that final quantities are available for the second environment loop if needed */
{
    int i, n; double dt;
#if defined(SINK_CALC_LOCAL_ANGLEWEIGHTS) && !defined(SINK_FOLLOW_ACCRETED_ANGMOM)
    bool gradrho_leased = false;
    if(N_active_loc_Sink > 0) {
        std::vector<int> sink_ids((size_t)N_active_loc_Sink);
        for(int s = 0; s < N_active_loc_Sink; ++s) {sink_ids[(size_t)s] = (int)SinkTempInfo[s].index;}
        particle_arena::HostFields grad_lease;
        const particle_arena::Slots slots{sink_ids.data(), 0, N_active_loc_Sink, particle_arena::layout_stamp()};
        if(particle_arena::host_acquire(particle_arena::FG_GRAD, slots, particle_arena::Side::Host,
                                        particle_arena::Access::ReadWrite, particle_arena::HostUse::Module,
                                        "sink_long_range_rp_gradrho", grad_lease)) {
            particle_arena::Column col = grad_lease.edit(particle_arena::Record::Particle,
                                                         offsetof(struct particle_data, GradRho));
            if(col.data != nullptr) {
                for(int s = 0; s < N_active_loc_Sink; ++s) {
                    Vec3<MyFloat> gr{0, 0, 1};
                    if(SinkTempInfo[s].Mgas_in_Kernel > 0) {
                        const double fac = SinkTempInfo[s].Jgas_in_Kernel.norm_sq();
                        if(fac > 0) {gr = SinkTempInfo[s].Jgas_in_Kernel * (1. / sqrt(fac));}
                    }
                    memcpy(col.data + (size_t)s * col.stride, &gr, sizeof(gr));
                }
                grad_lease.publish();
                /* Complete any async discrete-device scatter before the OpenMP loop below writes
                 * adjacent P[n] fields and before host gravity-tree source fills read P[n].GradRho.
                 * Fast no-op on UVM-coherent builds where publish() writes synchronously on host. */
                particle_arena::wait_host_ready(particle_arena::fields(particle_arena::FG_GRAD),
                                                "sink_long_range_rp_gradrho_publish");
                gradrho_leased = true;
            } else {
                grad_lease.discard();
            }
        }
    }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) private(n, dt) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, N_active_loc_Sink))
#endif
    for(i=0; i<N_active_loc_Sink; i++)
    {
        n = SinkTempInfo[i].index;
        dt = get_particle_feedback_timestep_in_physical(n, P);
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
        dt = P[n].dt_since_last_gas_search;
#endif
        P[n].Sink_Mdot=0;  /* always initialize/default to zero accretion rate */
#ifdef SINK_RIAF_SUBEDDINGTON_MODEL
        P[n].Sink_Mdot_ROI=0;
#endif
#if defined(SINK_CALC_LOCAL_ANGLEWEIGHTS) && !defined(SINK_FOLLOW_ACCRETED_ANGMOM)
        if(!gradrho_leased) {set_sink_long_range_rp(i, n);}
#else
        set_sink_long_range_rp(i, n);
#endif
        set_sink_mdot(i, n, dt);
        set_sink_drag(i, n, dt);
        set_sink_new_mass(i, n, dt);
        /* results dumped to 'sink_details' files at the end of sink_final_operations so that BH mass is corrected for mass loss to radiation/bal outflows */
    }// for(i=0; i<N_active_loc_Sink; i++)
    /* No arena invalidate needed under UVM-canonical: arena aliases host P[],
     * the set_sink_* helpers' host writes ARE the arena write — coherent by
     * construction. */
}


#ifdef SINGLE_STAR_MERGE_AWAY_CLOSE_BINARIES
/* routine to assess whether stellar properties allow for a star to be merged if in a too-close binary */
int is_star_eligible_for_binary_merge_away(int j)
{
    int merge_key = 1;
    if(P[j].ProtoStellarStage < 5) {merge_key = 0;} /* only allow mergers once the stars reach the main sequence */
    double star_age = DMAX(evaluate_time_since_t_initial_in_Gyr(P[j].ProtoStellarAge), 1.e-5) / UNIT_TIME_IN_GYR; /* time since the sink formed, not since its last stage change (ZAMS) */
    if(P[j].Sink_Mass < 2.*P[j].Sink_Mdot*star_age) {merge_key = 0;} /* dont allow mergers if the star is still growing very rapidly */
    return merge_key;
}
#endif


#endif // top-level flag
