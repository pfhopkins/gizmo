#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>
#include <atomic>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "../declarations/allvars.h"
#include "../declarations/multifluid_helpers.h"
#include "../core/proto.h"
#include "../domain/gpu_domain.h"
#include "../mesh/ghost_writeback.h"
#include "../system/gpu_particles_arena.h"
#include "../core/wakeup_sidecar.h"
#include "../mesh/kernel.h"
#include "../gravity/ags_functions.h"
#include "predict_functions.h"
#include "timestep_control.h"
#if defined(DM_SIDM)
#include "../sidm/sidm_helper_functions.h"
#ifdef GRAIN_COLLISIONS
#include "../solids/grain_helper_functions.h"
#endif
#endif
#ifdef COSMIC_RAY_FLUID
#include "../eos/cosmic_ray_fluid/cosmic_ray_functions.h"
#endif

#ifdef DIVBCLEANING_DEDNER
static void dedner_host_fastest_wavespeed(double *fastwavespeed_out, double *fastwavedecay_out);
#endif

#if defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM) && defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_TAG_ANCHOR)
/* Fused 5*K-double commutative reduction for nuclear-zoom special-particle state:
 * [0..3K-1]: xyz (MAX), [3K..4K-1]: special_particle_mass (MAX), [4K..5K-1]: accreted_mass (SUM).
 * Single contiguous MPI_Datatype (count=1) prevents MPI from splitting a record across callbacks. */
struct NuclearZoomReduction {
    MPI_Datatype type = MPI_DATATYPE_NULL;
    MPI_Op op = MPI_OP_NULL;
};
static void nuclear_zoom_reduce_op(void *in, void *inout, int *len, MPI_Datatype *)
{
    constexpr int K = SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM;
    constexpr int N = 5 * K;
    const double *src = static_cast<const double *>(in);
    double *dst = static_cast<double *>(inout);
    for(int r = 0; r < *len; ++r, src += N, dst += N) {
        for(int j = 0; j < 4 * K; ++j) {
            if(src[j] > dst[j]) {dst[j] = src[j];}
        }
        for(int j = 4 * K; j < 5 * K; ++j) {
            dst[j] += src[j];
        }
    }
}
static int nuclear_zoom_reduction_release(MPI_Comm, int, void *value, void *)
{
    auto &r = *static_cast<NuclearZoomReduction *>(value);
    const int op_rc = MPI_Op_free(&r.op);
    const int ty_rc = MPI_Type_free(&r.type);
    return op_rc == MPI_SUCCESS ? ty_rc : op_rc;
}
static void nuclear_zoom_allreduce(const double *loc_buf, double *glob_buf)
{
    static NuclearZoomReduction reduction;
    static const bool registered = [] {
        int initialized = 0, finalized = 0;
        MPI_Initialized(&initialized);
        MPI_Finalized(&finalized);
        int key = MPI_KEYVAL_INVALID;
        return initialized && !finalized &&
               MPI_Type_contiguous(5 * SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM, MPI_DOUBLE, &reduction.type) == MPI_SUCCESS &&
               MPI_Type_commit(&reduction.type) == MPI_SUCCESS &&
               MPI_Op_create(nuclear_zoom_reduce_op, 1, &reduction.op) == MPI_SUCCESS &&
               MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, nuclear_zoom_reduction_release, &key, nullptr) == MPI_SUCCESS &&
               MPI_Comm_set_attr(MPI_COMM_SELF, key, &reduction) == MPI_SUCCESS &&
               MPI_Comm_free_keyval(&key) == MPI_SUCCESS;
    }();
    if(!registered || reduction.op == MPI_OP_NULL) {
        gizmo_fatal_hard_exit_reviewed(90002005, "nuclear-zoom reduction outside its MPI lifetime or registration failed",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    MPI_Allreduce(loc_buf, glob_buf, 1, reduction.type, reduction.op, MPI_COMM_WORLD);
}
#endif

/* Fused 26-double commutative reduction for full-sync displacement + Dedner wavespeed:
 * [0..17]: SUM (v[6], mnm[6], count[6]), [18..23]: MIN (min_mass[6]), [24..25]: MAX (wavespeed, wavedecay). */
struct DispDednerReduction {
    MPI_Datatype type = MPI_DATATYPE_NULL;
    MPI_Op op = MPI_OP_NULL;
};
static void disp_dedner_reduce_op(void *in, void *inout, int *len, MPI_Datatype *)
{
    constexpr int N = 26;
    const double *src = static_cast<const double *>(in);
    double *dst = static_cast<double *>(inout);
    for(int r = 0; r < *len; ++r, src += N, dst += N) {
        for(int j = 0; j < 18; ++j) {dst[j] += src[j];}
        for(int j = 18; j < 24; ++j) {if(src[j] < dst[j]) {dst[j] = src[j];}}
        for(int j = 24; j < 26; ++j) {if(src[j] > dst[j]) {dst[j] = src[j];}}
    }
}
static int disp_dedner_reduction_release(MPI_Comm, int, void *value, void *)
{
    auto &r = *static_cast<DispDednerReduction *>(value);
    const int op_rc = MPI_Op_free(&r.op);
    const int ty_rc = MPI_Type_free(&r.type);
    return op_rc == MPI_SUCCESS ? ty_rc : op_rc;
}
static void disp_dedner_allreduce(const double loc_buf[26], double glob_buf[26])
{
    static DispDednerReduction reduction;
    static const bool registered = [] {
        int initialized = 0, finalized = 0;
        MPI_Initialized(&initialized);
        MPI_Finalized(&finalized);
        int key = MPI_KEYVAL_INVALID;
        return initialized && !finalized &&
               MPI_Type_contiguous(26, MPI_DOUBLE, &reduction.type) == MPI_SUCCESS &&
               MPI_Type_commit(&reduction.type) == MPI_SUCCESS &&
               MPI_Op_create(disp_dedner_reduce_op, 1, &reduction.op) == MPI_SUCCESS &&
               MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, disp_dedner_reduction_release, &key, nullptr) == MPI_SUCCESS &&
               MPI_Comm_set_attr(MPI_COMM_SELF, key, &reduction) == MPI_SUCCESS &&
               MPI_Comm_free_keyval(&key) == MPI_SUCCESS;
    }();
    if(!registered || reduction.op == MPI_OP_NULL) {
        gizmo_fatal_hard_exit_reviewed(90002006, "disp-dedner reduction outside its MPI lifetime or registration failed",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    MPI_Allreduce(loc_buf, glob_buf, 1, reduction.type, reduction.op, MPI_COMM_WORLD);
}
static void find_dt_displacement_constraint_impl(double hfac, bool fused_dedner);
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
static void apply_nuclear_zoom_global_state(const double *glob_zoom,
                                            const int special_particle_active_with_this_index[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM],
                                            double special_particle_mass_local[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM])
{
    constexpr int K = SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM;
    for(int k = 0; k < K; k++) {
        const double x0 = glob_zoom[3 * k + 0];
        const double x1 = glob_zoom[3 * k + 1];
        const double x2 = glob_zoom[3 * k + 2];
        const double mass_to_sum_global_k = glob_zoom[4 * K + k];
        double mass_global_k = glob_zoom[3 * K + k];
        if(x0 > -1.e10) {
            All.SpecialParticle_Position_ForRefinement[k] = {x0, x1, x2};
            if(special_particle_active_with_this_index[k] >= 0) {
                P[special_particle_active_with_this_index[k]].Mass += mass_to_sum_global_k;
                host_walk_shadow_update_particle(special_particle_active_with_this_index[k]);
                special_particle_mass_local[k] += mass_to_sum_global_k;
            }
            All.Mass_Accreted_By_SpecialParticle[k] = 0;
            mass_global_k += mass_to_sum_global_k;
        }
        if(mass_global_k > 0) {
            All.Mass_of_SpecialParticle[k] = mass_global_k;
        }
    }
}
#endif

/*! \file timestep.c
 *  routines for assigning new timesteps
 */
/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified
 * substantially by Phil Hopkins (phopkins@caltech.edu) for GIZMO; these
 * modifications include the addition of various timestep criteria, the WAKEUP
 * additions, and various changes of units and variable naming conventions throughout,
 * as well as timestep conditions for all physics and alternative solver options
 * and different timestep schemes entirely.
 */

static double dt_displacement = 0;

static inline void resolve_step_and_bin(int ii, integertime raw_step,
                                        integertime *ti_out, int *bin_out,
                                        int *hit_step_one, int *hit_timeline_end);

void TimestepBinState::load()
{
    load_totals();
    memcpy(first, FirstInTimeBin, sizeof(first));
    memcpy(last, LastInTimeBin, sizeof(last));
}

void TimestepBinState::load_totals()
{
    memcpy(count, TimeBinCount, sizeof(count));
    memcpy(gas, TimeBinCountGas, sizeof(gas));
    memcpy(sink, TimeBinCountSink, sizeof(sink));
#ifdef GALSF
    memcpy(sfr, TimeBinSfr, sizeof(sfr));
#endif
#ifdef SINK_PARTICLES
    memcpy(sink_mass, TimeBin_Sink_mass, sizeof(sink_mass));
    memcpy(sink_dynamical_mass, TimeBin_Sink_dynamicalmass, sizeof(sink_dynamical_mass));
    memcpy(sink_mdot, TimeBin_Sink_Mdot, sizeof(sink_mdot));
    memcpy(sink_medd, TimeBin_Sink_Medd, sizeof(sink_medd));
#endif
}

void TimestepBinState::store() const
{
    store_totals();
    memcpy(FirstInTimeBin, first, sizeof(first));
    memcpy(LastInTimeBin, last, sizeof(last));
}

void TimestepBinState::store_totals() const
{
    memcpy(TimeBinCount, count, sizeof(count));
    memcpy(TimeBinCountGas, gas, sizeof(gas));
    memcpy(TimeBinCountSink, sink, sizeof(sink));
#ifdef GALSF
    memcpy(TimeBinSfr, sfr, sizeof(sfr));
#endif
#ifdef SINK_PARTICLES
    memcpy(TimeBin_Sink_mass, sink_mass, sizeof(sink_mass));
    memcpy(TimeBin_Sink_dynamicalmass, sink_dynamical_mass, sizeof(sink_dynamical_mass));
    memcpy(TimeBin_Sink_Mdot, sink_mdot, sizeof(sink_mdot));
    memcpy(TimeBin_Sink_Medd, sink_medd, sizeof(sink_medd));
#endif
}

static integertime compute_raw_step(int idx, integertime min_step, integertime max_step)
{
    (void)min_step;
    (void)max_step;
#ifdef FORCE_EQUAL_TIMESTEPS
    (void)idx;
    return min_step;  /* note that the dilation factor is already applied to min_step above - re-applying here would double-count it */
#else
    double aphys_loc;
    integertime ts_loc = get_timestep(idx, &aphys_loc, 0);
#if defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    if(ts_loc < 0) {ts_loc = min_step;}
    if(is_particle_a_special_zoom_target(idx)) {
        if(ts_loc > min_step) {ts_loc = min_step;}
        if(ts_loc > max_step) {ts_loc = max_step;}
    }
#endif
    return ts_loc;
#endif
}

TimestepBinEntry host_timestep_proposal(int i, integertime min_step, integertime max_step)
{
    TimestepBinEntry step{};
    int hit_one = 0, hit_end = 0;
    resolve_step_and_bin(i, compute_raw_step(i, min_step, max_step), &step.ti, &step.bin, &hit_one, &hit_end);
    step.flags = hit_one | (hit_end << 1);
    return step;
}




/*! This function advances the system in momentum space, i.e. it does apply the 'kick' operation after the
 *  forces have been computed. Additionally, it assigns new timesteps to particles. At start-up, a
 *  half-timestep is carried out, as well as at the end of the simulation. In between, the half-step kick that
 *  ends the previous timestep and the half-step kick for the new timestep are combined into one operation.
 */
#if defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM) && !defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_TAG_ANCHOR)
static integertime process_wake_ups(double *zoom_buf,
                                    const int special_particle_active_with_this_index[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM],
                                    double special_particle_mass_local[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM]);
#else
static integertime process_wake_ups();
#endif

integertime find_timesteps(void)
{
    cpu_charge(CPU_MISC, measure_time());

    [[maybe_unused]] int i, bin, binold;
    [[maybe_unused]] integertime ti_step, ti_min, ti_stepmax, ti_max;
    integertime ti_min_glob = 0, ti_max_glob = 0;
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
    int special_particle_active_with_this_index[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM], j_specialpartical_counter=0;
    double xyz_local[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM][3], xyz_global[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM][3], special_particle_mass_local[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM]={0}, special_particle_mass_global[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM]={0};
    for(i=0;i<SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM;i++) {special_particle_active_with_this_index[i] = -1; xyz_local[i][0]=xyz_local[i][1]=xyz_local[i][2] = -MAX_REAL_NUMBER;}
#endif

    const bool need_disp = (All.HighestActiveTimeBin == All.HighestOccupiedTimeBin || dt_displacement == 0);
#ifdef DIVBCLEANING_DEDNER
    const bool need_dedner = ((All.HighestActiveTimeBin == All.HighestOccupiedTimeBin) || (All.FastestWaveSpeed == 0));
    if(need_disp) {
        find_dt_displacement_constraint_impl(All.cf_hubble_a * All.cf_atime * All.cf_atime, need_dedner && All.ComovingIntegrationOn);
    }
    if(need_dedner && !(need_disp && All.ComovingIntegrationOn))
    {
        double fastwavespeed = 0.0;
        double fastwavedecay = 0.0;
        if(!gizmo_gpu_dedner_fastest_wavespeed(&fastwavespeed, &fastwavedecay)) {
            dedner_host_fastest_wavespeed(&fastwavespeed, &fastwavedecay);
        }
        /* if desired, can just do this by domain; otherwise we use an MPI call over all domains to collect */
        double loc_wave[2] = {fastwavespeed, fastwavedecay};
        double glob_wave[2] = {fastwavespeed, fastwavedecay};
        MPI_Allreduce(loc_wave, glob_wave, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        /* now set the variables */
        All.FastestWaveSpeed = glob_wave[0];
        All.FastestWaveDecay = glob_wave[1];
    }
#else
    if(need_disp)
        find_dt_displacement_constraint(All.cf_hubble_a * All.cf_atime * All.cf_atime);
#endif

    StepActiveDeviceView active;
    const bool have_device_active = step_borrow_active_device(active);
    if(!have_device_active) {step_materialize_active();}
    const int active_count = have_device_active ? active.count : int(ActiveParticleList.size());
#if defined(FORCE_EQUAL_TIMESTEPS) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    ti_max = 0;
    ti_min = TIMEBASE;
#if !defined(FORCE_EQUAL_TIMESTEPS) && defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    if(!step_zoom_bounds(active_count, ti_min, ti_max))
    {
        step_materialize_active();
        const long n_zoom = (long) ActiveParticleList.size();
        const int *act_zoom = ActiveParticleList.data();
        if(!(n_zoom > 0 && n_zoom <= (long)INT_MAX && gpu_timestep_zoom_minmax((int)n_zoom, &ti_min, &ti_max)))
        {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(min:ti_min) reduction(max:ti_max) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n_zoom))
#endif
        for(long kz = 0; kz < n_zoom; kz++)
        {
            const int iz = act_zoom[kz];
            const integertime ts = (is_particle_a_special_zoom_target(iz) == 0) ? P[iz].dt_step : TIMEBASE;
            if(ts < ti_min) {ti_min = ts;}
            if(ts > ti_max) {ti_max = ts;}
        }
        }
    }
#else
    step_materialize_active();
    for (int i : ActiveParticleList)
    {
        /* get_timestep freezes any dilation factor and returns the raw timeline step (already converted by 1/f). */
        double aphys;
        ti_step = get_timestep(i, &aphys, 0);
        if(ti_step < ti_min) {ti_min = ti_step;}
        if(ti_step > ti_max) {ti_max = ti_step;}
    }
#endif
    if(ti_min > (dt_displacement / All.Timebase_interval)) {ti_min = (dt_displacement / All.Timebase_interval);}

    ti_step = TIMEBASE;
    while(ti_step > ti_min) {ti_step >>= 1;}
    ti_stepmax = TIMEBASE;
    while(ti_stepmax > ti_max) {ti_stepmax >>= 1;}
    integertime step_extrema[2] = {-ti_step, ti_stepmax};
    MPI_Allreduce(MPI_IN_PLACE, step_extrema, 2, MPI_TYPE_TIME, MPI_MAX, MPI_COMM_WORLD);
    ti_min_glob = -step_extrema[0];
    ti_max_glob = step_extrema[1];
#if !defined(FORCE_EQUAL_TIMESTEPS) && defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
#if defined(USE_TIMESTEP_DILATION_FOR_ZOOMS)
    ti_min_glob <<= 2; // 2^N times min timestep - shift to N bins higher
#else
    ti_min_glob <<= 4; // 2^N times min timestep - shift to N bins higher
#endif
    if(ti_min_glob > ti_max_glob) {ti_min_glob = ti_max_glob;}
#endif
#endif


    /* Fuse domain_record_step_work + get_timestep + bin computation in a single OpenMP pass
     * over ActiveParticleList, then apply the existing incremental timebin relinking so
     * within-bin encounter order stays identical across thread counts. */
    TimestepCommitSummary summary{};
    if(gpu_timestep_commit(summary, active_count, dt_displacement, ti_min_glob, ti_max_glob))
    {
        if(gizmo_controlled_stop_local_reason() == NULL) {
            summary.bins.store_totals();
            if(summary.flags & 1) {(void)get_timestep_bin(1);}
            if(summary.flags & 2) {
                printf("we are beyond the end of the timeline (task=%d) -- clamping ti_step and requesting controlled stop\n", ThisTask);
                fflush(stdout);
                endrun(90001005);
            }
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
            for(int k = 0; k < summary.zoom_count; ++k) {
                special_particle_active_with_this_index[k] = summary.zoom_ids[k];
                special_particle_mass_local[k] = summary.zoom_mass[k];
                memcpy(xyz_local[k], summary.zoom_pos[k], sizeof(xyz_local[k]));
            }
#endif
        }
    }
    else
    {
        step_materialize_active();
        const long n_steps = (long)ActiveParticleList.size();
        if(n_steps > 0) {
            /* Host timestep_raw_step reads DensityAroundParticle (FG_GRAD) and
             * Sink_TimeBinGasNeighbor/Sink_dr_to_NearestGasNeighbor (FG_TIMEBIN). */
            particle_arena::wait_host_ready(
                particle_arena::fields(particle_arena::FG_GRAD)
                | particle_arena::fields(particle_arena::FG_TIMEBIN)
                | particle_arena::fields(particle_arena::FG_GEOM)
                | particle_arena::fields(particle_arena::FG_TIDAL)
                | particle_arena::fields(particle_arena::FG_RT),
                "find_timesteps_host");
        }
        OTH_HOST_ACQ_SITE(TimestepHost, n_steps > 0);
        const int steps_threaded = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_steps);
        const int records_threaded = steps_threaded || gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n_steps);
        std::vector<TimestepBinEntry> step_bin_arr;
        int any_past_timeline_end = 0;
        int any_ti_step_one = 0;
        bool use_fused_parallel = steps_threaded;
        if(use_fused_parallel)
        {
            try {step_bin_arr.resize((size_t)n_steps);}
            catch(const std::bad_alloc &) {use_fused_parallel = false;}
        }
        if(use_fused_parallel)
        {
            const int *act = ActiveParticleList.data();
#ifdef _OPENMP
            const int step_chunk = gizmo_omp_particle_chunk((long long) n_steps);
#pragma omp parallel for schedule(dynamic, step_chunk) if(steps_threaded) reduction(|:any_past_timeline_end,any_ti_step_one)
#endif
            for(long k = 0; k < n_steps; k++)
            {
                const int ii = act[k];
                domain_record_step_work(ii);
                const auto step = host_timestep_proposal(ii, ti_min_glob, ti_max_glob);
                step_bin_arr[(size_t)k] = step;
                any_ti_step_one |= (step.flags & 1) != 0;
                any_past_timeline_end |= (step.flags & 2) != 0;
            }
            if(any_ti_step_one) {
                (void)get_timestep_bin(1);
            }
            if(any_past_timeline_end) {
                printf("we are beyond the end of the timeline (task=%d) -- clamping ti_step and requesting controlled stop\n", ThisTask); fflush(stdout);
                endrun(90001005);
            }
        }
        else if(records_threaded)
        {
            const int *act = ActiveParticleList.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(long k = 0; k < n_steps; k++) {domain_record_step_work(act[k]);}
        }

        /* Keep incremental relinking in encounter order on the host fallback too. */
        if(n_steps > 0) {step_timebins_host_edit();}
        TimestepBinState bins;
        if(n_steps > 0) {bins.load();}
        for(long k_act = 0; k_act < n_steps; k_act++)
        {
            i = ActiveParticleList[k_act];
            TimestepBinEntry step;
            if(use_fused_parallel) {
                step = step_bin_arr[(size_t)k_act];
            } else {
                if(!records_threaded) {domain_record_step_work(i);}
                step = host_timestep_proposal(i, ti_min_glob, ti_max_glob);
                if(step.flags & 1) {(void)get_timestep_bin(1);}
                if(step.flags & 2) {
                    printf("we are beyond the end of the timeline (task=%d) -- clamping ti_step and requesting controlled stop\n", ThisTask);
                    fflush(stdout);
                    endrun(90001005);
                }
            }
            bins.relink(i, step.bin, P, CellP, PrevInTimeBin, NextInTimeBin, true);
            P[i].Ti_begstep += P[i].dt_step;
            P[i].dt_step = step.ti;
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
            update_sink_gas_search_schedule(i, P, All.Ti_Current);
#endif
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
            if(is_particle_a_special_zoom_target(i) && P[i].Mass > 0) {
                const int k = j_specialpartical_counter++;
                xyz_local[k][0] = P[i].Pos[0];
                xyz_local[k][1] = P[i].Pos[1];
                xyz_local[k][2] = P[i].Pos[2];
                special_particle_active_with_this_index[k] = i;
                special_particle_mass_local[k] = P[i].Mass;
            }
#endif
        }
        if(n_steps > 0) {bins.store();}
    }

#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
    double loc_zoom[5 * SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM];
    {
        constexpr int K = SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM;
        for(int k = 0; k < K; k++) {
            loc_zoom[3 * k + 0] = xyz_local[k][0];
            loc_zoom[3 * k + 1] = xyz_local[k][1];
            loc_zoom[3 * k + 2] = xyz_local[k][2];
            loc_zoom[3 * K + k] = special_particle_mass_local[k];
            loc_zoom[4 * K + k] = All.Mass_Accreted_By_SpecialParticle[k];
        }
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_TAG_ANCHOR
        double glob_zoom[5 * K];
        nuclear_zoom_allreduce(loc_zoom, glob_zoom);
        apply_nuclear_zoom_global_state(glob_zoom, special_particle_active_with_this_index, special_particle_mass_local);
#endif
    }
    (void)xyz_global; (void)special_particle_mass_global;
#endif

#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_TAG_ANCHOR
    update_tag_anchor_refinement_center(); // override slot 0 with the tag-derived anchor (COM or densest tagged cell); the Type-3 scan above leaves slot 0 unset in this mode since there are no Type-3 special particles
#endif


#ifdef PMGRID
    if(All.PM_Ti_endstep == All.Ti_Current)	/* need to do long-range kick */
    {
        ti_step = TIMEBASE;
        while(ti_step > (dt_displacement / All.Timebase_interval)) {ti_step >>= 1;}
        if(ti_step > (All.PM_Ti_endstep - All.PM_Ti_begstep))	/* PM-timestep wants to increase */
        {
            bin = get_timestep_bin(ti_step);
            binold = get_timestep_bin(All.PM_Ti_endstep - All.PM_Ti_begstep);
            while(TimeBinActive[bin] == 0 && bin > binold) {bin--;}	/* make sure the new step is synchronized */
            ti_step = GET_INTEGERTIME_FROM_TIMEBIN(bin);
        }
        if(All.Ti_Current == TIMEBASE) {ti_step = 0;} /* we here finish the last timestep. */
        All.PM_Ti_begstep = All.PM_Ti_endstep;
        All.PM_Ti_endstep = All.PM_Ti_begstep + ti_step;
    }
#endif

#if defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM) && !defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_TAG_ANCHOR)
    const integertime next_kick = process_wake_ups(loc_zoom, special_particle_active_with_this_index, special_particle_mass_local);
#else
    const integertime next_kick = process_wake_ups();
#endif
#ifdef SINK_PARTICLES
    {
        long long active_nongas_glob = -1;
        if(!sync_point_global_active_nongas_count(&active_nongas_glob) || active_nongas_glob != 0) {
            sink_invalidate_summary_cache();
        }
    }
#endif
#ifdef KETJU_REGULARIZATION
    step_materialize_active();
    OTH_RAW_HOST_ACQ_IF(!ActiveParticleList.empty());
    ketju_find_regions();
#endif
    cpu_charge(CPU_FIND_TIMESTEPS, measure_time());
    return next_kick;
}



/*! This function normally (for flag==0) returns the maximum allowed timestep of a particle, expressed in
 *  terms of the integer mapping that is used to represent the total simulated timespan. The physical
 *  acceleration is returned in aphys. The latter is used in conjunction with the PSEUDOSYMMETRIC integration
 *  option, which also makes of the second function of get_timestep. When it is called with a finite timestep
 *  for flag, it returns the physical acceleration that would lead to this timestep, assuming timestep
 *  criterion 0.
 */
#ifdef COSMIC_RAY_FLUID
/* Courant step of a cosmic-ray bin moving at speed cr_speed across a cell of (comoving) size L_particle */
double cosmic_ray_courant_dt(double L_particle, double cr_speed) {return 0.4 * (L_particle*All.cf_atime) / cr_speed;}
#endif
#ifdef COSMIC_RAY_FLUID
/* the transport step of CR bin k_CRegy in gas cell p (comoving size L_particle): the Courant step at the larger of the
   free-streaming speed (capped by the signal speed) and the diffusion speed, both capped by the reduced speed of light */
double cosmic_ray_transport_dt(int p, int k_CRegy, double L_particle)
{
    double kappa_cr_eff = fabs(CellP[p].CosmicRayDiffusionCoeff[k_CRegy]);
    kappa_cr_eff *= cosmicrayfluid_rsol_corrfac(k_CRegy); // account for RSOL factor as it actually appears in the flux eqn in code units with this RSOL form
    double cr_m1_speed = CRFLUID_REDUCED_C_CODE(k_CRegy);
    double cr_speed = cr_m1_speed;
    cr_speed = DMAX( DMIN(cr_m1_speed , CellP[p].MaxSignalVel) , DMIN(cr_m1_speed , kappa_cr_eff/(P[p].Get_Particle_Size()*All.cf_atime))); // default to min of free-streaming/diffusion speed
    return cosmic_ray_courant_dt(L_particle, cr_speed);
}
#endif



/*! This function computes an upper limit ('dt_displacement') to the global timestep of the system based on
 *  the rms velocities of particles. For cosmological simulations, the criterion used is that the rms
 *  displacement should be at most a fraction MaxRMSDisplacementFac of the mean particle separation. Note that
 *  the latter is estimated using the assigned particle masses, separately for each particle type. If comoving
 *  integration is not used, the function imposes no constraint on the timestep.
 */
void find_dt_displacement_constraint(double hfac /*!<  should be  a^2*H(a)  */ )
{
    find_dt_displacement_constraint_impl(hfac, false);
}

static void find_dt_displacement_constraint_impl(double hfac, bool fused_dedner)
{
    int i, type;
    long long count_sum[6];
    double v[6], v_sum[6], mim[6], mnm[6], min_mass[6], mean_mass[6];
    double dt, dmean, asmth = 0;

    dt_displacement = All.MaxSizeTimestep;

    if(All.ComovingIntegrationOn)
    {
        long long count_ll[6];
        for(type = 0; type < 6; type++)
        {
            count_ll[type] = 0;
            v[type] = 0;
            mim[type] = 1.0e30;
            mnm[type] = 0;
        }

        if(!gpu_domain_displacement_stats(NumPart, v, mim, mnm, count_ll))
        {
            for(i = 0; i < NumPart; i++)
            {
                if(P[i].Mass > 0)
                {
                    double v2 = P[i].Vel.norm_sq();
                    if(v2 > 0 && isfinite(v2)) {
                        count_ll[P[i].Type]++;
                        if(P[i].Type == 0) {v[P[i].Type] += P[i].Mass * v2;} else {v[P[i].Type] += v2;} /* for gas use a weighted average to deal with extreme cell-mass difference situations */
                        if(mim[P[i].Type] > P[i].Mass) {mim[P[i].Type] = P[i].Mass;}
                        mnm[P[i].Type] += P[i].Mass;
                    }
                }
            }
        }
        /* Fuse v[6], mnm[6], count[6] SUM + mim[6] MIN + optional Dedner wavespeed MAX into 1 MPI_Allreduce. */
        double pack_loc[26], pack_glob[26];
        for(type = 0; type < 6; type++)
        {
            pack_loc[type]      = v[type];
            pack_loc[6 + type]  = mnm[type];
            pack_loc[12 + type] = (double) count_ll[type];
            pack_loc[18 + type] = mim[type];
        }
        pack_loc[24] = 0.0;
        pack_loc[25] = 0.0;
#ifdef DIVBCLEANING_DEDNER
        if(fused_dedner)
        {
            double fastwavespeed = 0.0, fastwavedecay = 0.0;
            if(!gizmo_gpu_dedner_fastest_wavespeed(&fastwavespeed, &fastwavedecay)) {
                dedner_host_fastest_wavespeed(&fastwavespeed, &fastwavedecay);
            }
            pack_loc[24] = fastwavespeed;
            pack_loc[25] = fastwavedecay;
        }
#else
        (void)fused_dedner;
#endif
        disp_dedner_allreduce(pack_loc, pack_glob);
        for(type = 0; type < 6; type++)
        {
            v_sum[type]     = pack_glob[type];
            mean_mass[type] = pack_glob[6 + type];
            count_sum[type] = llround(pack_glob[12 + type]);
            min_mass[type]  = pack_glob[18 + type];
        }
#ifdef DIVBCLEANING_DEDNER
        if(fused_dedner)
        {
            All.FastestWaveSpeed = pack_glob[24];
            All.FastestWaveDecay = pack_glob[25];
        }
#endif
        if(mean_mass[0] > 0) {v_sum[0] /= mean_mass[0];} /* for gas use a weighted average to deal with extreme cell-mass difference situations */

#ifdef GALSF
        /* add star and gas particles together to treat them on equal footing, using the original gas particle spacing. */
        double vsum0_0 = v_sum[0], minmass0_0 = min_mass[0], meanmass0_0 = mean_mass[0]; long long countsum0_0=count_sum[0];
        v_sum[0] += v_sum[4]; count_sum[0] += count_sum[4];
        if(count_sum[0] > 0) {
            if(count_sum[4]<=1 || (v_sum[0]+v_sum[4])*count_sum[4] < v_sum[4]*(count_sum[0]+count_sum[4])) {
                v_sum[4] += vsum0_0; count_sum[4] += countsum0_0; mean_mass[4] += meanmass0_0; min_mass[4] = DMAX(DMAX(min_mass[4],minmass0_0),mean_mass[4]/count_sum[4]);}}
        //v_sum[4] = v_sum[0]; count_sum[4] = count_sum[0]; if(count_sum[0] > 0) {min_mass[0] = min_mass[4] = (mean_mass[0] + mean_mass[4]) / count_sum[0];}
#ifdef SINK_PARTICLES
        vsum0_0 = v_sum[0]; minmass0_0 = min_mass[0]; meanmass0_0 = mean_mass[0]; countsum0_0=count_sum[0];
        v_sum[0] += v_sum[5]; count_sum[0] += count_sum[5];
        if(count_sum[0] > 0) {
            if(count_sum[5]<=1 || (v_sum[0]+v_sum[5])*count_sum[5] < v_sum[5]*(count_sum[0]+count_sum[5])) {
                v_sum[5] += vsum0_0; count_sum[5] += countsum0_0; mean_mass[5] += meanmass0_0; min_mass[5] = DMAX(DMAX(min_mass[5],minmass0_0),mean_mass[5]/count_sum[5]);}}
        //v_sum[5] = v_sum[0]; count_sum[5] = count_sum[0]; min_mass[5] = min_mass[0];
#endif
#ifdef SPECIAL_POINT_MOTION
        v_sum[SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES] = v_sum[0];
        count_sum[SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES] = count_sum[0];
        min_mass[SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES] = min_mass[0];
#endif
#endif

        if(ThisTask == 0) {printf("Global displacement time constraint computation: \n");}
        for(type = 0; type < 6; type++)
        {
            if(count_sum[type] > 0 && v_sum[type] > 0)
            {
#ifdef GALSF
                if(type == 0 || type == 4)
#else
                if(type == 0)
#endif
                    dmean = pow(min_mass[type] / (All.OmegaBaryon * 3 * All.Hubble_H0_CodeUnits * All.Hubble_H0_CodeUnits / (8 * M_PI * All.G)), 1.0 / 3);
                else
                    dmean = pow(min_mass[type] / ((All.OmegaMatter - All.OmegaBaryon) * 3 * All.Hubble_H0_CodeUnits * All.Hubble_H0_CodeUnits / (8 * M_PI * All.G)), 1.0 / 3);

#ifdef SINK_PARTICLES
                if(type == 5) {dmean = pow(min_mass[type] / (All.OmegaBaryon * 3 * All.Hubble_H0_CodeUnits * All.Hubble_H0_CodeUnits / (8 * M_PI * All.G)), 1.0 / 3);}
#endif
                dt = All.MaxRMSDisplacementFac * hfac * dmean / sqrt(v_sum[type] / count_sum[type]);

#ifdef PMGRID
                asmth = All.Asmth[0];
#ifdef PM_PLACEHIGHRESREGION
                if(((1 << type) & (PM_PLACEHIGHRESREGION))) {asmth = All.Asmth[1];}
#endif
                if(asmth < dmean) {dt = All.MaxRMSDisplacementFac * hfac * asmth / sqrt(v_sum[type] / count_sum[type]);}
#endif
                if(ThisTask == 0) {printf(" ..type=%d  dmean=%g asmth=%g minmass=%g a=%g  sqrt(<p^2>)=%g  dlogmax=%g\n",type, dmean, asmth, min_mass[type], All.Time, sqrt(v_sum[type] / count_sum[type]), dt);}
                if(dt < dt_displacement && dt > 0) {dt_displacement = dt;}
            }
        }

        if(ThisTask == 0) {printf(" ..global displacement time constraint: %g  (All.MaxSizeTimestep=%g)\n", dt_displacement, All.MaxSizeTimestep);}
    }
}



int get_timestep_bin(integertime ti_step)
{
    int bin = -1;

    if(ti_step == 0)
        return 0;

    if(ti_step == 1)
    {
        printf("time-step of integer size 1 not allowed (task=%d)\n", ThisTask); fflush(stdout);
        endrun(90001006);
        return 0;   /* graceful: bad-stop set; return bin 0 (the loop below yields 0 for ti_step==1); drains at the find_timesteps poll */
    }

    while(ti_step)
    {
        bin++;
        ti_step >>= 1;
    }

    return bin;
}





/* Authoritative rebuild of the wakeup dirty sidecar from P[]. Runs when the
 * index mapping changed (domain decomp / rearrange / init) or on first use. */
void wakeup_sidecar_rebuild(void)
{
    if(WakeupDirty) {
        const int n_part    = NumPart;
        const int n_blk     = wakeup_sidecar_block_count(n_part);
        const int n_blk_cap = wakeup_sidecar_block_count(All.MaxPart);
        unsigned char *const wd = WakeupDirty;
        unsigned int  *const wb = WakeupDirtyBlock;
        int           *const wq = WakeupDirtyBlockQueue;
        if(wq) {wq[0] = 0; wq[1] = 0;}
#ifdef _OPENMP
        const int use_omp = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n_part);
#pragma omp parallel for schedule(static) if(use_omp)
#endif
        for(int b = 0; b < n_blk; b++) {
            const int lo = b << WAKEUP_DIRTY_BLOCK_SHIFT;
            const int hi = ((n_part - lo) > WAKEUP_DIRTY_BLOCK_SIZE) ? (lo + WAKEUP_DIRTY_BLOCK_SIZE) : n_part;
            unsigned int blk_dirty = 0u;
            for(int i = lo; i < hi; i++) {
                const unsigned char d = (P[i].wakeup != 0) ? 1 : 0;
                wd[i] = d;
                if(d) {blk_dirty = 1u;}
            }
            if(wb) {wb[b] = blk_dirty;}
            if(blk_dirty && wq) {
                const int qpos = __atomic_fetch_add(&wq[0], 1, __ATOMIC_RELAXED);
                if(qpos < WakeupDirtyBlockQueueCap) {wq[2 + qpos] = b;}
                else {__atomic_store_n(&wq[1], 1, __ATOMIC_RELAXED);}
            }
        }
        if(wb) {
            for(int b = n_blk; b < n_blk_cap; b++) {wb[b] = 0u;}
        }
    }
    WakeupDirtyValid = 1;
}

/* The particles the last process_wake_ups moved to a shorter step (particles_woken_last). */
static std::vector<int> WokenParticles;

integertime step_local_next_kick(void)
{
    integertime next = TIMEBASE;
    if(TimeBinCount[0]) {return All.Ti_Current < next ? All.Ti_Current : next;}
    for(int b = 1; b < TIMEBINS; ++b) {
        if(!TimeBinCount[b]) {continue;}
        const integertime dt = GET_INTEGERTIME_FROM_TIMEBIN(b);
        const integertime kick = (All.Ti_Current / dt) * dt + dt;
        if(kick < next) {next = kick;}
    }
    return next;
}

#if defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM) && !defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_TAG_ANCHOR)
static integertime process_wake_ups(double *zoom_buf,
                                    const int special_particle_active_with_this_index[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM],
                                    double special_particle_mass_local[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM])
#else
static integertime process_wake_ups()
#endif
{
    ghost_writeback_finish_wakeup_prezeroed_gpu_async();
    WokenParticles.clear();
    step_reset_wakeups();
#ifdef FORCE_EQUAL_TIMESTEPS
    StepControlReduction next{0, {-step_local_next_kick(), 0, 0}, 0};
#if defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM) && !defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_TAG_ANCHOR)
    gizmo_reduce_step_control_with_zoom(next, zoom_buf);
    apply_nuclear_zoom_global_state(zoom_buf, special_particle_active_with_this_index, special_particle_mass_local);
#else
    gizmo_reduce_step_control(next);
#endif
    return -next.max[0];
#else
    int floor = TIMEBINS;
    for(int b = 0; b < TIMEBINS; ++b) {
        if(TimeBinActive[b] && TimeBinCount[b] > 0) {floor = b; break;}
    }
    StepControlReduction wake{0, {-step_local_next_kick(), NeedToWakeupParticles_local, -floor}, 0};
#if defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM) && !defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_TAG_ANCHOR)
    gizmo_reduce_step_control_with_zoom(wake, zoom_buf);
    apply_nuclear_zoom_global_state(zoom_buf, special_particle_active_with_this_index, special_particle_mass_local);
#else
    gizmo_reduce_step_control(wake);
#endif
    const integertime ti_next_kick_global = -wake.max[0];
    if(wake.stop != 0 || gizmo_controlled_stop_code() != 0 || gizmo_controlled_stop_local_reason() != NULL) {
        NeedToWakeupParticles = 0;
        NeedToWakeupParticles_local = 0;
        return ti_next_kick_global;
    }

    PRINT_STATUS("Predicting next timestep: %g", (ti_next_kick_global - All.Ti_Current) * All.Timebase_interval);
    NeedToWakeupParticles = wake.max[1];
    if(!NeedToWakeupParticles) {
        NeedToWakeupParticles_local = 0;
        return ti_next_kick_global;
    }

    int max_time_bin_active = 0;
    for(int b = 0; b < TIMEBINS; ++b) {
        if(ti_next_kick_global % (((integertime)1) << b) == 0) {max_time_bin_active = b;}
    }
    int wakeup_bin_offset = 0;
    while(((integertime)1 << wakeup_bin_offset) < (integertime)WAKEUP) {wakeup_bin_offset++;}

    int i, n = 0, bin, binold, prev, next;
    /* Cap relative wakeups at the lowest occupied and active bin. This keeps
     * successive neighbourhood shells from ratcheting down the timestep. */
    const int lowest_occupied_active_bin = -wake.max[2];

        if(step_commit_wakeups(max_time_bin_active, lowest_occupied_active_bin, wakeup_bin_offset, &n)) {
            NumForceUpdate += n;
        } else {
            particle_arena::wait_host_ready(particle_arena::fields(particle_arena::FG_TIMEBIN), "process_wake_ups_host");
            OTH_HOST_ACQ_SITE(WakeupHost, WakeupDirtyBlockQueue && (WakeupDirtyBlockQueue[0] > 0 || WakeupDirtyBlockQueue[1]));
	/* Dirty-sidecar scan: 2-level coarse block bitmap (WakeupDirtyBlock, ~9 KB in L1)
	 * + contiguous WakeupDirty byte array. Tiny-N steps with 0 or few dirty blocks
	 * run in O(N_dirty_blocks) without touching clean particles; large-N steps with
	 * many dirty blocks scan dirty blocks in parallel and process candidates in exact
	 * ascending index order. Rebuild from P[] if the index mapping changed since the
	 * last scan (domain decomp / subfind / init). */
	if(WakeupDirty && !WakeupDirtyValid) { wakeup_sidecar_rebuild(); }

	auto process_one_wakeup_candidate = [&](int idx_p) {
#if !defined(AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE)
	    if(P[idx_p].Type != 0) {return;} // only gas particles can be awakened
#endif
	    if(P[idx_p].Mass <= 0) {return;}
	    binold = P[idx_p].TimeBin;
	    if(TimeBinActive[binold]) {return;}

	    int waker_bin = -1;
	    if(P[idx_p].wakeup > 0) {
		/* hydro wakeup: target timestep = dt_waker / WAKEUP */
		waker_bin = wakeup_timebin_from_flag(P[idx_p].wakeup);
		bin = IMAX(0, waker_bin - wakeup_bin_offset);
		/* Floor at the lowest-currently-occupied-and-active bin (see comment
		 * above the i-loop). Prevents the multiplicative wakeup cascade. */
		if(bin < lowest_occupied_active_bin) bin = lowest_occupied_active_bin;
	    } else {
		/* generic wakeup (sinks, merge, etc.): the highest bin active at the next kick, lowered below to one active now */
		bin = max_time_bin_active;
	    }
#ifndef HYDRO_MESHLESS_FINITE_VOLUME
	    /* a hydro-woken cell that closes its old step and opens the new one now (new_step_starts_now below) needs only a bin
	       that is active now, which its target is (at or below its waker's); a truncated step must still end at the next kick */
	    const int hydro_wake_starts_now = (P[idx_p].wakeup > 0) && bin < TIMEBINS && TimeBinActive[bin] && (P[idx_p].integertime_step() == GET_INTEGERTIME_FROM_TIMEBIN(binold));
#else
	    const int hydro_wake_starts_now = 0;
#endif
	    if(bin > max_time_bin_active && !hydro_wake_starts_now) {bin = max_time_bin_active;} /* must be active at next kick */
	    if(bin >= binold) {bin = binold;} /* don't increase timestep */
	    else {while(bin > 0 && !TimeBinActive[bin]) {bin--;}} /* and active now: the new step starts now, so it must end on its bin's schedule */
#ifdef STOP_WHEN_BELOW_MINTIMESTEP
	    /* Check the final assigned bin against MinSizeTimestep (after clamping). Without this, the wakeup-application
	     * path could silently floor at bin 0 (dt ~ Timebase_interval) bypassing the get_timestep() warning. */
	    if(bin != binold && P[idx_p].wakeup > 0) {
		double dt_assigned_physical = (double)GET_INTEGERTIME_FROM_TIMEBIN(bin) * All.Timebase_interval;
		if(dt_assigned_physical < All.MinSizeTimestep) {
		    printf("\n[WAKEUP-MINTIMESTEP] ABORT: rank=%d i=%d ID=%llu Type=%d  binold=%d -> bin=%d  waker_bin=%d  wakeup_bin_offset=%d  dt_assigned_physical=%g < MinSizeTimestep=%g  Mass=%g\n",
			ThisTask, idx_p, (unsigned long long)P[idx_p].ID, P[idx_p].Type, binold, bin,
			waker_bin, wakeup_bin_offset,
			dt_assigned_physical, All.MinSizeTimestep, P[idx_p].Mass);
		    if(P[idx_p].Type == 0) {
			printf("[WAKEUP-MINTIMESTEP]   Pressure=%g Density=%g InternalEnergy=%g MaxSignalVel=%g\n",
			    CellP[idx_p].Pressure, CellP[idx_p].Density, CellP[idx_p].InternalEnergy, CellP[idx_p].MaxSignalVel);
		    }
		    fflush(stdout);
		    endrun(889);
		}
	    }
#endif

	    if(bin != binold)
	    {
		/* Only the active set is drifted each step, so a particle woken here can still be behind the current
		   time. Its old step ends now, so it is drifted to now first: moving its clock forward without the
		   drift would drop that interval's motion and every predicted quantity. The neighbour indexes are told
		   right after find_timesteps returns (run.cc). */
		if(P[idx_p].Ti_current < All.Ti_Current) {drift_particle(idx_p, All.Ti_Current);}
		integertime tstart = P[idx_p].Ti_begstep + P[idx_p].integertime_step(); /* the step this particle is actually on, which a previous demotion may have truncated below its bin length */
#ifdef TURB_DRIVING
		const integertime ti_previous_step_start = P[idx_p].Ti_begstep;
#endif
		integertime t_2 = P[idx_p].Ti_current;
		if(t_2 > tstart) {tstart = t_2;}
		integertime tend = All.Ti_Current;
#if !defined(HYDRO_MESHLESS_FINITE_VOLUME)
		const integertime old_midpoint = P[idx_p].Ti_begstep + P[idx_p].integertime_step() / 2;
		const int new_step_starts_now = (P[idx_p].integertime_step() == GET_INTEGERTIME_FROM_TIMEBIN(binold)); /* a truncated step (a spawned element's first step, sink_swallow_and_kick.cc) has no midpoint to continue from */
#elif (HYDRO_FIX_MESH_MOTION >= 5)
		const integertime old_midpoint = P[idx_p].Ti_begstep + P[idx_p].integertime_step() / 2;
		const int new_step_starts_now = (P[idx_p].integertime_step() == GET_INTEGERTIME_FROM_TIMEBIN(binold));
#endif

                if(n == 0) {step_timebins_host_edit();}
		TimeBinCount[binold]--;
		if(P[idx_p].Type == 0) {TimeBinCountGas[binold]--;}
		if(P[idx_p].Type == 5) {TimeBinCountSink[binold]--;}
		prev = PrevInTimeBin[idx_p];
		next = NextInTimeBin[idx_p];

		if(FirstInTimeBin[binold] == idx_p) {FirstInTimeBin[binold] = next;}
		if(LastInTimeBin[binold] == idx_p) {LastInTimeBin[binold] = prev;}
		if(prev >= 0) {NextInTimeBin[prev] = next;}
		if(next >= 0) {PrevInTimeBin[next] = prev;}

		if(TimeBinCount[bin] > 0)
		{
		    PrevInTimeBin[idx_p] = LastInTimeBin[bin];
		    NextInTimeBin[LastInTimeBin[bin]] = idx_p;
		    NextInTimeBin[idx_p] = -1;
		    LastInTimeBin[bin] = idx_p;
		}
		else
		{
		    FirstInTimeBin[bin] = LastInTimeBin[bin] = idx_p;
		    PrevInTimeBin[idx_p] = NextInTimeBin[idx_p] = -1;
		}
		TimeBinCount[bin]++;
		if(P[idx_p].Type == 0) {TimeBinCountGas[bin]++;}
		if(P[idx_p].Type == 5) {TimeBinCountSink[bin]++;}
		P[idx_p].TimeBin = bin;
		NumForceUpdate++;
		n++;
		WokenParticles.push_back(idx_p);

#ifndef HYDRO_MESHLESS_FINITE_VOLUME
		/* The old step kicked this particle only to its midpoint, so that is where its velocity and
		   energy stand, whether the wake-up falls before or after it. The new step starts now, and its
		   first half-kick is only run for particles that were already active when this step began, so
		   this one never gets it. Complete the old step here, carrying the particle from its midpoint
		   to now with the acceleration and energy rate that step used (a particle that is not active
		   only has them from its own last solve), and give it the first half-kick of the new step
		   below. Only the interval the old step really applied is undone, not the second half it
		   never reached. (Finite-volume gas runs its first kick by time bin, so it gets the first
		   half-kick but not this completion of the old step. A particle in the cases excluded above
		   gets no kick.) */
		if(new_step_starts_now) {do_the_kick(idx_p, old_midpoint, All.Ti_Current, P[idx_p].Ti_current, 1);}
#elif (HYDRO_FIX_MESH_MOTION >= 5)
		/* Under HYDRO_MESHLESS_FINITE_VOLUME, do_first_halfstep_kick scans TimeBinActive rather than
		   ActiveParticleList, so the woken cell will receive its new step's opening half-kick there;
		   here we only carry Vel and ParticleVel from the old step's midpoint to now so that opening
		   kick starts from the current time rather than piling onto the old step's half-kick. */
		if(new_step_starts_now) {do_the_kick(idx_p, old_midpoint, All.Ti_Current, P[idx_p].Ti_current, 1);}
#endif
		if(tend < tstart) {set_predicted_quantities_for_extra_physics(idx_p);}
		/* The old step ends at the current system time, so the interval the applied kick already covered is
		   not integrated twice, and the new step starts there. A step is still read from integertime_step(),
		   never derived from the bin. */
		P[idx_p].Ti_begstep = All.Ti_Current; P[idx_p].dt_step = GET_INTEGERTIME_FROM_TIMEBIN(bin);
#if defined(USE_TIMESTEP_DILATION_FOR_ZOOMS)
        /* a wakeup starts a new step for this particle, so freeze its dilation factor at the
           position it now holds, as a normal timestep assignment would. Where the old step was
           completed above, that kick covered time under the old step's factor and so had to come
           first; the interval of the new step is converted with the factor frozen here. */
        P[idx_p].TimestepDilationFactor = return_timestep_dilation_factor(idx_p, P);
#endif
#ifdef TURB_DRIVING
		turb_accel_refresh_for_new_step(idx_p, ti_previous_step_start);
#endif
#if !defined(HYDRO_MESHLESS_FINITE_VOLUME) && !defined(HYDRO_EXPLICIT_SWEPT_VOLUME)
		if(new_step_starts_now) {do_the_kick(idx_p, P[idx_p].Ti_begstep, P[idx_p].Ti_begstep + P[idx_p].integertime_step() / 2, P[idx_p].Ti_current, 0);} /* the first half-kick of the new step, as do_first_halfstep_kick gives an active particle */
		if(new_step_starts_now && P[idx_p].wakeup > 0) {
		    P[idx_p].wakeup = 0; /* served: left set, it would be read again at sync points before the cell is next active, which may now come after the next kick, and demote it a second time */
		    if(WakeupDirty) {WakeupDirty[idx_p] = 0;}
		}
#elif !defined(HYDRO_MESHLESS_FINITE_VOLUME) || (HYDRO_FIX_MESH_MOTION >= 5) /* MFM with swept volume, or MFV with mesh steering */
		/* Under HYDRO_MESHLESS_FINITE_VOLUME or HYDRO_EXPLICIT_SWEPT_VOLUME, do_first_halfstep_kick
		   scans TimeBinActive || Type==0 rather than ActiveParticleList, so the woken particle will
		   receive its new step's opening half-kick there; do not apply it a second time here. */
		if(new_step_starts_now && P[idx_p].wakeup > 0) {
		    P[idx_p].wakeup = 0;
		    if(WakeupDirty) {WakeupDirty[idx_p] = 0;}
		}
#endif
	    }
	};

	if(WakeupDirty && WakeupDirtyBlock) {
	    const int n_part = NumPart;
	    const int n_blk  = wakeup_sidecar_block_count(n_part);
	    unsigned char *const wd = WakeupDirty;
	    unsigned int  *const wb = WakeupDirtyBlock;
	    int           *const wq = WakeupDirtyBlockQueue;

	    const int q_cap = WakeupDirtyBlockQueueCap;
	    const int n_blk_cap = wakeup_sidecar_block_count(All.MaxPart);
	    auto requeue_still_dirty_block = [&](int b) {
		if(!wq) {return;}
		const int qpos = wq[0];
		if(qpos < q_cap) {
		    wq[2 + qpos] = b;
		    wq[0] = qpos + 1;
		} else {
		    wq[1] = 1;
		}
	    };

	    auto scan_dirty_block_direct = [&](int b) {
		const int lo = b << WAKEUP_DIRTY_BLOCK_SHIFT;
		const int hi = ((n_part - lo) > WAKEUP_DIRTY_BLOCK_SIZE) ? (lo + WAKEUP_DIRTY_BLOCK_SIZE) : n_part;
		bool still_dirty = false;
		int idx = lo;
		while(hi - idx >= 8) {
		    uint64_t w;
		    memcpy(&w, wd + idx, sizeof(w));
		    if(w == 0) {idx += 8; continue;}
		    for(int sub = 0; sub < 8; sub++) {
			const int p = idx + sub;
			if(!wd[p]) {continue;}
			if(!P[p].wakeup) {wd[p] = 0; continue;}
			process_one_wakeup_candidate(p);
			if(wd[p]) {still_dirty = true;}
		    }
		    idx += 8;
		}
		for(; idx < hi; idx++) {
		    if(!wd[idx]) {continue;}
		    if(!P[idx].wakeup) {wd[idx] = 0; continue;}
		    process_one_wakeup_candidate(idx);
		    if(wd[idx]) {still_dirty = true;}
		}
		if(!still_dirty) {wb[b] = 0u;}
		else {requeue_still_dirty_block(b);}
	    };

	    /* True O(1) idle-rank fast path and O(N_dirty_blocks) active path via the
	     * bounded dirty-block queue populated on atomic 0->1 bitmap transitions.
	     * Queue overflow (or absent queue) falls back cleanly to scanning wb[0..n_blk). */
	    int stack_blocks[64];
	    std::vector<int> heap_blocks;
	    const int *db_ptr = nullptr;
	    int n_db = 0;
	    bool use_full_bitmap_scan = false;

	    if(wq) {
		const int q_raw = wq[0];
		const int q_ovf = wq[1];
		if(!q_ovf && q_raw <= 0) {
		    /* Zero dirty blocks on this rank: O(1) exit, zero particle/bitmap scans. */
		    n_db = 0;
		} else if(!q_ovf) {
		    const int q_n = (q_raw < q_cap) ? q_raw : q_cap;
		    if(q_n <= 64) {
			for(int k = 0; k < q_n; k++) {
			    const int b = wq[2 + k];
			    if(b >= 0 && b < n_blk) {
				if(wb[b]) {stack_blocks[n_db++] = b;}
			    } else if(b >= n_blk && b < n_blk_cap) {
				wb[b] = 0u;
			    }
			}
			std::sort(stack_blocks, stack_blocks + n_db);
			n_db = (int)(std::unique(stack_blocks, stack_blocks + n_db) - stack_blocks);
			db_ptr = stack_blocks;
		    } else {
			try {
			    heap_blocks.reserve((size_t) q_n);
			    for(int k = 0; k < q_n; k++) {
				const int b = wq[2 + k];
				if(b >= 0 && b < n_blk) {
				    if(wb[b]) {heap_blocks.push_back(b);}
				} else if(b >= n_blk && b < n_blk_cap) {
				    wb[b] = 0u;
				}
			    }
			    std::sort(heap_blocks.begin(), heap_blocks.end());
			    heap_blocks.erase(std::unique(heap_blocks.begin(), heap_blocks.end()), heap_blocks.end());
			    db_ptr = heap_blocks.data();
			    n_db = (int) heap_blocks.size();
			} catch(const std::bad_alloc &) {
			    heap_blocks.clear();
			    use_full_bitmap_scan = true;
			}
		    }
		    /* Drain queue before processing; any block that stays dirty is re-enqueued. */
		    wq[0] = 0; wq[1] = 0;
		} else {
		    use_full_bitmap_scan = true;
		    wq[0] = 0; wq[1] = 0;
		}
	    } else {
		use_full_bitmap_scan = true;
	    }

	    if(use_full_bitmap_scan) {
		for(int b = n_blk; b < n_blk_cap; b++) {wb[b] = 0u;}
		try {
		    for(int b = 0; b < n_blk; b++) {if(wb[b]) {heap_blocks.push_back(b);}}
		    db_ptr = heap_blocks.data();
		    n_db = (int) heap_blocks.size();
		} catch(const std::bad_alloc &) {
		    heap_blocks.clear();
		    db_ptr = nullptr;
		    n_db = 0;
		}
	    }

	    bool parallel_done = false;
#ifdef _OPENMP
	    if(db_ptr && n_db >= 64 &&
	       gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n_db * (long long) WAKEUP_DIRTY_BLOCK_SIZE))
	    {
		std::vector<std::vector<int>> t_cands;
		bool alloc_ok = true;
		const int max_thr = (omp_get_max_threads() > 1) ? omp_get_max_threads() : 1;
		try {
		    t_cands.resize((size_t) max_thr);
		} catch(const std::bad_alloc &) {
		    alloc_ok = false;
		}
		if(alloc_ok) {
		    std::atomic<int> oom_flag{0};
		    int nthr_used = 1;
#pragma omp parallel num_threads(max_thr)
		    {
			const int nt  = omp_get_num_threads();
			const int tid = omp_get_thread_num();
			if(tid == 0) {nthr_used = nt;}
			const int b_lo = (int)(((long long) n_db * tid) / nt);
			const int b_hi = (int)(((long long) n_db * (tid + 1)) / nt);
			auto &mine = t_cands[(size_t) tid];
			try {
			    for(int kb = b_lo; kb < b_hi; kb++) {
				if(oom_flag.load(std::memory_order_relaxed)) {break;}
				const int b = db_ptr[kb];
				const int lo = b << WAKEUP_DIRTY_BLOCK_SHIFT;
				const int hi = ((n_part - lo) > WAKEUP_DIRTY_BLOCK_SIZE) ? (lo + WAKEUP_DIRTY_BLOCK_SIZE) : n_part;
				bool any_true = false;
				int idx = lo;
				while(hi - idx >= 8) {
				    uint64_t w;
				    memcpy(&w, wd + idx, sizeof(w));
				    if(w == 0) {idx += 8; continue;}
				    for(int sub = 0; sub < 8; sub++) {
					const int p = idx + sub;
					if(!wd[p]) {continue;}
					if(!P[p].wakeup) {wd[p] = 0; continue;}
					mine.push_back(p);
					any_true = true;
				    }
				    idx += 8;
				}
				for(; idx < hi; idx++) {
				    if(!wd[idx]) {continue;}
				    if(!P[idx].wakeup) {wd[idx] = 0; continue;}
				    mine.push_back(idx);
				    any_true = true;
				}
				if(!any_true) {wb[b] = 0u;}
			    }
			} catch(const std::bad_alloc &) {
			    oom_flag.store(1, std::memory_order_relaxed);
			}
		    }
		    if(!oom_flag.load(std::memory_order_relaxed)) {
			int cur_blk = -1;
			bool cur_blk_dirty = false;
			for(int t = 0; t < nthr_used; t++) {
			    for(int p : t_cands[(size_t) t]) {
				const int blk = p >> WAKEUP_DIRTY_BLOCK_SHIFT;
				if(blk != cur_blk) {
				    if(cur_blk >= 0) {
					if(!cur_blk_dirty) {wb[cur_blk] = 0u;}
					else {requeue_still_dirty_block(cur_blk);}
				    }
				    cur_blk = blk;
				    cur_blk_dirty = false;
				}
				process_one_wakeup_candidate(p);
				if(wd[p]) {cur_blk_dirty = true;}
			    }
			}
			if(cur_blk >= 0) {
			    if(!cur_blk_dirty) {wb[cur_blk] = 0u;}
			    else {requeue_still_dirty_block(cur_blk);}
			}
			parallel_done = true;
		    }
		}
	    }
#endif
	    if(!parallel_done) {
		if(db_ptr && n_db > 0) {
		    for(int kb = 0; kb < n_db; kb++) {
			const int b = db_ptr[kb];
			if(wb[b]) {scan_dirty_block_direct(b);}
		    }
		} else if(use_full_bitmap_scan) {
		    for(int b = 0; b < n_blk; b++) {
			if(wb[b]) {scan_dirty_block_direct(b);}
		    }
		}
	    }
	} else {
	    for(i = 0; i < NumPart; i++)
	    {
		if(WakeupDirty) {
		    if(!WakeupDirty[i]) {continue;}
		    if(!P[i].wakeup) {WakeupDirty[i] = 0; continue;}   /* superset false positive — self-clear */
		} else {
		    if(!P[i].wakeup) {continue;}
		}
		process_one_wakeup_candidate(i);
	    }
	}
        }

    /* Wakeups can change the next kick. Vote after committing them and carry
     * both their diagnostic count and any error reported by the commit. */
    StepControlReduction after{n, {-step_local_next_kick(), 0, 0}, 0};
    gizmo_reduce_step_control(after);
#ifdef SINK_PARTICLES
    if(after.sum > 0) {sink_invalidate_summary_cache();}
#endif
    if(ThisTask == 0 && after.sum > 0) {
        printf("%d%09d particles activated (in wakeup check).\n", (int)(after.sum / 1000000000), (int)(after.sum % 1000000000));
    }
    NeedToWakeupParticles = 0;
    NeedToWakeupParticles_local = 0;
    return -after.max[0];
#endif
}

/* The particles the last process_wake_ups moved to a shorter step, and how many.  A wake-up changes how
   fast a particle moves without kicking it through the active list: it re-freezes the particle's dilation
   factor, and under the finite-volume kick, which runs by active bin, a woken particle (always in a bin
   active now) is kicked with the active set although ActiveParticleList was built before it woke.  So the motion
   bounds that hold these particles are raised over them once the first half-kick has run. */
int particles_woken_last(const int **idx)
{
    *idx = WokenParticles.data();
    return (int)WokenParticles.size();
}




#ifdef BOX_SHEARING
void calc_shearing_box_pos_offset(void) /* function that calculates the shear-offset between the shear-periodic boundaries in a shearing box */
{
    /* Shearing_Box_*_Offset are macros (allvars.h:118-119) that already
       expand to (All.Shearing_Box_*_Offset). Use the bare macro names — the
       `All.` prefix was double-resolving via the macro and yielding
       "expected a member name" under nvc++. */
    Shearing_Box_Pos_Offset = Shearing_Box_Vel_Offset * All.Time;
    while(Shearing_Box_Pos_Offset > boxSize_Y) {Shearing_Box_Pos_Offset -= boxSize_Y;}
}
#endif


/* timestep_dilation_factor, unit_integertime_in_physical, get_physical_timestep_from_timebin,
   get_particle_timestep_in_physical, get_particle_feedback_timestep_in_physical: definitions now in
   timestep_functions.h (single source of truth).
   Include with non-inline linkage to provide externally-visible symbols. */
#undef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION
#define GIZMO_TIMESTEP_ASSIGN_HOST
#include "timestep_functions.h"
#undef GIZMO_TIMESTEP_ASSIGN_HOST

#ifdef DIVBCLEANING_DEDNER
static void dedner_host_fastest_wavespeed(double *fastwavespeed_out, double *fastwavedecay_out)
{
    double fastwavespeed = 0.0;
    double fastwavedecay = 0.0;
    const double fac_magnetic_pressure = 1. / All.cf_atime;
    const int n_gas = N_gas;
#ifdef _OPENMP
    const int wave_chunk = gizmo_omp_particle_chunk((long long) n_gas);
#pragma omp parallel for schedule(dynamic, wave_chunk) reduction(max:fastwavespeed,fastwavedecay)
#endif
    for(int i = 0; i < n_gas; i++)
    {
        if(P[i].Type == 0)
        {
            double vsig0 = 0.0, decay0 = 0.0;
            dedner_cell_wavespeed_core(i, P, CellP, fac_magnetic_pressure, &vsig0, &decay0);
            if(vsig0 > fastwavespeed) {fastwavespeed = vsig0;}
            if(decay0 > fastwavedecay) {fastwavedecay = decay0;}
        }
    }
    *fastwavespeed_out = fastwavespeed;
    *fastwavedecay_out = fastwavedecay;
}
#endif

static inline void resolve_step_and_bin(int ii, integertime raw_step,
                                        integertime *ti_out, int *bin_out,
                                        int *hit_step_one, int *hit_timeline_end)
{
    const TimestepBinEntry step = timestep_resolve_bin(raw_step, P[ii].TimeBin, All.Ti_Current, TimeBinActive);
    *ti_out = step.ti;
    *bin_out = step.bin;
    *hit_step_one |= (step.flags & 1) != 0;
    *hit_timeline_end |= (step.flags & 2) != 0;
}

double gas_courant_dt(int p, double size) {return timestep_gas_courant(p, size, P, CellP);}
double diffusion_timestep_prefactor(void) {return timestep_diffusion_prefactor();}

#ifdef RADTRANSFER
double radiation_courant_dt(int p, double size) {return timestep_radiation_courant(p, size, P, CellP);}
double radiation_transport_dt(int p, double dt, double size, double csnd, double diff, double *courant, double *superstep)
{
    return timestep_radiation_transport(p, dt, size, csnd, diff, courant, superstep, P, CellP);
}
#endif

integertime get_timestep(int p, double *aphys, int flag)
{
    const double dt_turb_drv =
#if defined(TURB_DRIVING) && !defined(TURB_DRIVING_UPDATE_FORCE_ON_TURBUPDATE)
        1.9 * st_return_dt_between_updates();
#else
        0.0;
#endif
    return timestep_raw_step(p, aphys, flag, dt_displacement, dt_turb_drv, P, CellP);
}



/* Timestep dilation for zoom-in runs with extreme dynamic range. The dilation factor f = 1/a <= 1
   is the rate at which a particle's clock advances relative to the global integer timeline: the
   assigned integer step is divided by f, and every conversion of an integer step back to physical
   time multiplies by f, so the physical landing time of the step is unchanged while the local
   dynamics are integrated more finely. f is frozen for each particle when its timestep is assigned
   (see get_timestep) and cached in P[].TimestepDilationFactor; read the cached value with
   timestep_dilation_factor(). The two functions below are the live evaluations, needed only where
   no cache exists: at timestep assignment, and for tree nodes. Both are built on the device-callable
   helpers in timestep_functions.h, so they sit below its inclusion. */

/* live dilation factor for particle i. Called at timestep assignment; all other consumers read the
   frozen value via timestep_dilation_factor(). */
double return_timestep_dilation_factor(int i, struct particle_data *pp)
{
    return timestep_live_dilation(i, pp);
}


/*! Live dilation factor at the center of mass of tree node 'no'. Host callers pass the
 *  global node array; see return_node_timestep_dilation_factor_P for the rationale. */
double return_node_timestep_dilation_factor(int no)
{
    return return_node_timestep_dilation_factor_P(no, Nodes);
}
