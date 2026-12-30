/*
 * ml_whole_state_census.cc
 *
 * Zero-mutation whole-state macro-stepper diagnostic census.
 * Zero mutation of P[]/CellP[]/All; zero cost when MLWholeStateMode == 0.
 */
#include "../declarations/allvars.h"
#include "../core/proto.h"

#ifdef ML_NEURAL_POTENTIAL

#include "ml_whole_state_census.h"

#ifdef GALSF_RESOLVEDISM_RECORDS
#include "../galaxy_sf/single_star_record.h"
#endif
#ifdef KETJU_REGULARIZATION
#include "../gravity/ketju/ketju_proto.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mpi.h>
#include <vector>

int g_ml_whole_state_mode_param = 0;

namespace {

static constexpr int WS_NK = 5;
static constexpr int WS_K_VALS[WS_NK] = {2, 4, 8, 16, 32};
static constexpr int WS_MAX_SAMPLE_FULL = 20;
static constexpr int WS_MAX_SAMPLE_SUB  = 20;
static constexpr int WS_MAX_LOCAL_SAMPLE = 2048;

static const char *lim_name(int id)
{
    switch(id) {
        case ML_TS_LIM_NONE:           return "grav/tidal";
        case ML_TS_LIM_NONGRAV_ACC:    return "nongrav_acc";
        case ML_TS_LIM_GAS_COURANT:    return "gas_CFL";
        case ML_TS_LIM_GAS_DIVV:       return "gas_divV";
        case ML_TS_LIM_DIFFUSION:      return "diffusion";
        case ML_TS_LIM_RAD_CR:         return "rad_CR";
        case ML_TS_LIM_AGS_SIDM_FUZZY: return "ags_sidm";
        case ML_TS_LIM_STELLAR_EVOL:   return "star_evol";
        case ML_TS_LIM_SINK_BINARY:    return "sink_bin";
        case ML_TS_LIM_GLOBAL_CAP:     return "global_cap";
        default:                       return "other";
    }
}

static double current_snapshot_io_cum(void)
{
    return gizmo_local_snapshot_io_sec();
}

static double read_proc_mem_available_bytes(void)
{
    FILE *fp = std::fopen("/proc/meminfo", "r");
    if(!fp) {return 0.0;}
    char line[256];
    double kb = 0.0;
    while(std::fgets(line, (int)sizeof(line), fp) != nullptr) {
        unsigned long long val = 0;
        if(std::sscanf(line, "MemAvailable: %llu kB", &val) == 1) {
            kb = (double)val;
            break;
        }
    }
    std::fclose(fp);
    return kb * 1024.0;
}

struct WsCensusState {
    bool initialized = false;
    bool finalized   = false;
    MPI_Comm node_comm = MPI_COMM_NULL;
    int node_rank = 0;
    int node_size = 1;

    /* Sampled final-state self-check verdicts (globally reduced via MPI_LAND) */
    int selfcheck_ran  = 0;
    int sc_byte_exact  = 0;
    int sc_mono_ok     = 0;
    int sc_inf_ctrl    = 0;
    int sc_cap_ctrl    = 0;

    /* Exact step-boundary ex-IO wallclock attribution (subtracting rank-local CPU_SNAPSHOT):
     *   [after_drift(n), end_find_timesteps(n)]     -> compute/forces/kicks/cooling/ts of step n
     *   [end_find_timesteps(n), after_drift(n+1)]   -> opening kick + drift out of step n
     * Both spans map strictly to step n's own class and (t0, t1] window membership. */
    long long n_steps_total = 0;
    long long n_full_steps  = 0;
    long long n_sub_steps   = 0;
    bool   have_step_begin   = false;
    double step_begin_wtime  = 0.0;
    double step_begin_io     = 0.0;
    bool   have_post_ts      = false;
    double post_ts_wtime     = 0.0;
    double post_ts_io        = 0.0;
    int    prev_was_full     = 0;
    int    prev_hab          = 0;
    int    prev_in_win[WS_NK]  = {0, 0, 0, 0, 0};
    int    prev_win_end[WS_NK] = {0, 0, 0, 0, 0};
    integertime win_end_ti[WS_NK] = {-1, -1, -1, -1, -1};

    double    total_wall_s       = 0.0;
    double    full_wall_s        = 0.0;
    double    sub_wall_s         = 0.0;
    double    census_self_wall_s = 0.0;
    long long bin_steps[TIMEBINS] = {};
    double    bin_wall_s[TIMEBINS] = {};

    /* Synchronized full-box macro-window admission counters per K */
    long long n_win_admitted[WS_NK]       = {};
    long long n_fail_align[WS_NK]         = {};
    long long n_fail_nextout[WS_NK]       = {};
    long long n_fail_disp[WS_NK]          = {};
    long long n_fail_pm[WS_NK]            = {};
    long long n_fail_overflow[WS_NK]      = {};
    double    win_wall_s[WS_NK]           = {}; /* total ex-IO wallclock (full+sub) inside admitted (t0, t0+K*dti_top] */
    double    endpoint_full_wall_s[WS_NK] = {}; /* full-step ex-IO wallclock at admitted window endpoints t1 */

    /* Post-assignment read-only limiter & headroom histograms (summed locally, reduced collectively) */
    int n_sampled_full = 0;
    int n_sampled_sub  = 0;
    long long n_diag_all    = 0;
    long long n_diag_gas    = 0;
    long long n_diag_dmstar = 0;
    long long n_diag_sink   = 0;
    long long uncap_dom_all[ML_TS_LIM_COUNT]    = {};
    long long uncap_dom_gas[ML_TS_LIM_COUNT]    = {};
    long long uncap_dom_dmstar[ML_TS_LIM_COUNT] = {};
    long long uncap_dom_sink[ML_TS_LIM_COUNT]   = {};
    long long cap_dom_all[ML_TS_LIM_COUNT]      = {};
    long long cap_hit_max_ts   = 0;
    long long cap_hit_disp     = 0;
    long long cap_hit_minfloor = 0;

    /* Headroom ratios vs actual assigned timeline step (K = 2,4,8,16) */
    long long hr_uncap_ge[4] = {}; /* dt_uncap_tl / dt_actual_tl >= 2,4,8,16 */
    long long hr_uncov_ge[4] = {}; /* dt_uncov_tl / dt_actual_tl >= 2,4,8,16 */

    /* Node-local incremental RAM gate peaks (fail-closed on missing meminfo or uncounted modules) */
    int    mem_avail_valid       = 1;
    int    ram_estimate_complete = 1;
    double peak_delta_ram_node_b = 0.0;
    double min_mem_avail_node_b  = 0.0;
    double peak_ram_ratio        = 0.0;
    double peak_b_part_node      = 0.0;
    double peak_b_cell_node      = 0.0;
    double peak_b_ext_node       = 0.0;
    double peak_b_scratch_node   = 0.0;
};

static WsCensusState g_ws;

static void charge_step_wall(double dt_exio, int is_full, int hab,
                             const int in_win[WS_NK], const int win_end[WS_NK])
{
    if(dt_exio <= 0.0) {return;}
    g_ws.total_wall_s += dt_exio;
    if(is_full) {g_ws.full_wall_s += dt_exio;}
    else        {g_ws.sub_wall_s  += dt_exio;}
    if(hab >= 0 && hab < TIMEBINS) {g_ws.bin_wall_s[hab] += dt_exio;}
    for(int k = 0; k < WS_NK; ++k) {
        if(in_win[k]) {g_ws.win_wall_s[k] += dt_exio;}
        if(is_full && win_end[k]) {g_ws.endpoint_full_wall_s[k] += dt_exio;}
    }
}

static void update_node_ram_gate(void)
{
    if(g_ws.node_comm == MPI_COMM_NULL) {
        g_ws.mem_avail_valid = 0;
        return;
    }
    const double b_part = (double)All.MaxPart * (double)sizeof(struct particle_data);
    const double b_cell = (double)All.MaxPartGas * (double)sizeof(struct gas_cell_data);

    /* Explicit allowlist of saved checkpoint payloads (multiplied by N_buf = 3):
     *   Core arrays: P[MaxPart], CellP[MaxPartGas]
     *   RNG state:   random_generator (gizmo_rng_t) + SelRnd
     *   Optional:    CHIMES (gasVariables + abundances), SingleStars records,
     *                TURB_DRIVING (StRng + mode arrays + timestamps),
     *                OUTPUT_MASS_METAL_ENERGY_LEDGER (ledger_restart_bytes),
     *                KETJU_REGULARIZATION (ketju_restart_bytes). */
    double b_ext = (double)sizeof(gizmo_rng_t) + (double)sizeof(SelRnd);
#ifdef CHIMES
    b_ext += (double)All.MaxPartGas * ((double)sizeof(struct gasVariables)
           + (double)ChimesGlobalVars.totalNumberOfSpecies * (double)sizeof(ChimesFloat));
#endif
#ifdef GALSF_RESOLVEDISM_RECORDS
    b_ext += (double)SingleStars.capacity * (double)(sizeof(struct single_star_record) + sizeof(uint8_t));
#endif
#ifdef TURB_DRIVING
    b_ext += (double)sizeof(StRng.s) + (double)sizeof(StNModes)
           + (double)StNModes * 16.0 * (double)sizeof(double)
           + (double)sizeof(StTPrev) + (double)sizeof(StTUpdatedAt);
#endif
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
    b_ext += (double)ledger_restart_bytes();
#endif
#ifdef KETJU_REGULARIZATION
    b_ext += (double)ketju_restart_bytes();
#endif

    /* Fixed per-rank staging caps + domain_exchange() migration peak + solver peak (1x):
     *   partBuf <= MaxPart*sizeof(particle_data), gasBuf <= MaxPartGas*sizeof(gas_cell_data),
     *   keyBuf <= MaxPart*sizeof(peanokey), CHIMES send/recv/temp buffers,
     *   SingleStars send+recv vector upper bound, and MG solver peak bytes. */
    const double l_log_stage = (16.0 + 64.0) * 1024.0 * 1024.0; /* 16 MiB log buffer + 64 MiB staging cap */
    double b_mig_peak = b_part + b_cell + (double)All.MaxPart * (double)sizeof(peanokey);
#ifdef CHIMES
    b_mig_peak += (double)All.MaxPartGas * (double)sizeof(struct gasVariables)
                + (2.0 * (double)All.MaxPartGas + 1.0)
                  * (double)ChimesGlobalVars.totalNumberOfSpecies * (double)sizeof(ChimesFloat);
#endif
#ifdef GALSF_RESOLVEDISM_RECORDS
    b_mig_peak += 2.0 * (double)(SingleStars.capacity + All.MaxPart) * (double)sizeof(struct single_star_record)
                + 2.0 * (double)NTask * (double)sizeof(std::vector<struct single_star_record>);
#endif
    double b_solver_peak = 0.0;
#ifdef MHD_MODIFIED_GRADIENT
    /* Conservative upper bound on GIZMO-side MG arrays; external HYPRE/PARDISO
     * internal hierarchy allocations remain opaque and keep ram_estimate_complete=0. */
    b_solver_peak += (double)mg_gradient_correction_peak_bytes();
#if !defined(MHD_MODIFIED_GRADIENT_CG_ONLY)
    /* External HYPRE/PARDISO internal matrix & hierarchy allocations are opaque to GIZMO:
     * keep mg_gradient_correction_peak_bytes() as a partial lower bound and fail closed to
     * INCONCLUSIVE (or FAIL if even the measured floor > 0.70). */
    g_ws.ram_estimate_complete = 0;
#endif
#endif
    const double b_scratch      = l_log_stage + b_mig_peak + b_solver_peak;
    const double delta_ram_rank = 3.0 * (b_part + b_cell + b_ext) + b_scratch;

    double loc[5] = {delta_ram_rank, b_part, b_cell, b_ext, b_scratch};
    double sum[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    MPI_Allreduce(loc, sum, 5, MPI_DOUBLE, MPI_SUM, g_ws.node_comm);

    double mem_avail = 0.0;
    if(g_ws.node_rank == 0) {
        mem_avail = read_proc_mem_available_bytes();
    }
    MPI_Bcast(&mem_avail, 1, MPI_DOUBLE, 0, g_ws.node_comm);

    if(sum[0] > g_ws.peak_delta_ram_node_b) {
        g_ws.peak_delta_ram_node_b = sum[0];
        g_ws.peak_b_part_node      = sum[1];
        g_ws.peak_b_cell_node      = sum[2];
        g_ws.peak_b_ext_node       = sum[3];
        g_ws.peak_b_scratch_node   = sum[4];
    }
    if(mem_avail > 0.0) {
        if(g_ws.min_mem_avail_node_b <= 0.0 || mem_avail < g_ws.min_mem_avail_node_b) {
            g_ws.min_mem_avail_node_b = mem_avail;
        }
        const double ratio = sum[0] / mem_avail;
        if(ratio > g_ws.peak_ram_ratio) {
            g_ws.peak_ram_ratio = ratio;
        }
    } else {
        g_ws.mem_avail_valid = 0; /* fail-closed: missing /proc/meminfo must never report PASS */
    }
}

/* Post-assignment read-only limiter sampling (note: under SUPER_TIMESTEP_DIFFUSION,
 * production find_timesteps() has already advanced Super_Timestep_j/Dt_Explicit for
 * the next substep, while dt_act_tl reflects the step just assigned). */
static void sample_active_limiters(double dt_disp)
{
    const int n_act = (int)ActiveParticleList.size();
    if(n_act <= 0 || P == nullptr) {return;}
    const int stride = (n_act > WS_MAX_LOCAL_SAMPLE) ? (n_act / WS_MAX_LOCAL_SAMPLE) : 1;
    const double pinf = std::numeric_limits<double>::infinity();
    const double hr_thresh[4] = {2.0, 4.0, 8.0, 16.0};

    int sampled = 0;
    for(int k = 0; k < n_act && sampled < WS_MAX_LOCAL_SAMPLE; k += stride) {
        const int p = ActiveParticleList[k];
        if(p < 0 || p >= NumPart) {continue;}
        if(P[p].Mass <= 0.0) {continue;}
        if(P[p].Type == 0 && (CellP == nullptr || p >= N_gas)) {continue;}

        const TimestepReadOnlyDiagResult r_uncap =
            gizmo_timestep_diag_readonly_host(p, P, CellP, pinf, pinf, true);
        const TimestepReadOnlyDiagResult r_cap =
            gizmo_timestep_diag_readonly_host(p, P, CellP, All.MaxSizeTimestep, dt_disp, true);

        const int du = (r_uncap.dom_lim_id < (uint8_t)ML_TS_LIM_COUNT)
                     ? (int)r_uncap.dom_lim_id : (int)ML_TS_LIM_GLOBAL_CAP;
        const int dc = (r_cap.dom_lim_id < (uint8_t)ML_TS_LIM_COUNT)
                     ? (int)r_cap.dom_lim_id : (int)ML_TS_LIM_GLOBAL_CAP;

        g_ws.n_diag_all++;
        g_ws.uncap_dom_all[du]++;
        g_ws.cap_dom_all[dc]++;
        if(r_cap.hit_max_ts)    {g_ws.cap_hit_max_ts++;}
        if(r_cap.hit_disp_cap)  {g_ws.cap_hit_disp++;}
        if(r_cap.hit_min_floor) {g_ws.cap_hit_minfloor++;}

        if(P[p].Type == 0) {
            g_ws.n_diag_gas++;
            g_ws.uncap_dom_gas[du]++;
        } else if(P[p].Type == 5) {
            g_ws.n_diag_sink++;
            g_ws.uncap_dom_sink[du]++;
        } else {
            g_ws.n_diag_dmstar++;
            g_ws.uncap_dom_dmstar[du]++;
        }

        const double dt_act_tl = (double)P[p].integertime_step() * All.Timebase_interval;
        if(dt_act_tl > 0.0) {
            const double r_u = r_uncap.dt_timeline / dt_act_tl;
            const double r_v = r_uncap.dt_uncov / dt_act_tl;
            for(int b = 0; b < 4; ++b) {
                if(r_u >= hr_thresh[b]) {g_ws.hr_uncap_ge[b]++;}
                if(r_v >= hr_thresh[b]) {g_ws.hr_uncov_ge[b]++;}
            }
        }
        sampled++;
    }
}

/* Collective full report emitter: called periodically on full steps (so wall-killed jobs
 * preserve complete measurements) and once more on clean finalize. */
static void emit_census_report(const char *tag)
{
    constexpr int N_RED = 4 + 5 * ML_TS_LIM_COUNT + 3 + 8;
    long long loc[N_RED]  = {};
    long long glob[N_RED] = {};
    int off = 0;
    loc[off++] = g_ws.n_diag_all;
    loc[off++] = g_ws.n_diag_gas;
    loc[off++] = g_ws.n_diag_dmstar;
    loc[off++] = g_ws.n_diag_sink;
    for(int i = 0; i < ML_TS_LIM_COUNT; ++i) {loc[off++] = g_ws.uncap_dom_all[i];}
    for(int i = 0; i < ML_TS_LIM_COUNT; ++i) {loc[off++] = g_ws.uncap_dom_gas[i];}
    for(int i = 0; i < ML_TS_LIM_COUNT; ++i) {loc[off++] = g_ws.uncap_dom_dmstar[i];}
    for(int i = 0; i < ML_TS_LIM_COUNT; ++i) {loc[off++] = g_ws.uncap_dom_sink[i];}
    for(int i = 0; i < ML_TS_LIM_COUNT; ++i) {loc[off++] = g_ws.cap_dom_all[i];}
    loc[off++] = g_ws.cap_hit_max_ts;
    loc[off++] = g_ws.cap_hit_disp;
    loc[off++] = g_ws.cap_hit_minfloor;
    for(int b = 0; b < 4; ++b) {loc[off++] = g_ws.hr_uncap_ge[b];}
    for(int b = 0; b < 4; ++b) {loc[off++] = g_ws.hr_uncov_ge[b];}
    MPI_Allreduce(loc, glob, N_RED, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    double ram_max_loc[6] = {g_ws.peak_delta_ram_node_b, g_ws.peak_ram_ratio,
                             g_ws.peak_b_part_node, g_ws.peak_b_cell_node,
                             g_ws.peak_b_ext_node, g_ws.peak_b_scratch_node};
    double ram_max_glob[6] = {};
    MPI_Allreduce(ram_max_loc, ram_max_glob, 6, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    double mem_min_loc = (g_ws.min_mem_avail_node_b > 0.0) ? g_ws.min_mem_avail_node_b : 1.0e30;
    double mem_min_glob = 0.0;
    MPI_Allreduce(&mem_min_loc, &mem_min_glob, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);

    int ram_flags_loc[2]  = {g_ws.mem_avail_valid, g_ws.ram_estimate_complete};
    int ram_flags_glob[2] = {0, 0};
    MPI_Allreduce(ram_flags_loc, ram_flags_glob, 2, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    if(ThisTask == 0) {
        const double inv_w = (g_ws.total_wall_s > 0.0) ? (1.0 / g_ws.total_wall_s) : 0.0;
        const double c_top = (g_ws.n_full_steps > 0) ? (g_ws.full_wall_s / (double)g_ws.n_full_steps) : 0.0;
        const double c_sub = (g_ws.n_sub_steps  > 0) ? (g_ws.sub_wall_s  / (double)g_ws.n_sub_steps)  : 0.0;
        const double gib   = 1024.0 * 1024.0 * 1024.0;

        const char *ram_verdict = "INCONCLUSIVE";
        if(ram_flags_glob[0]) {
            if(ram_max_glob[1] > 0.70)       {ram_verdict = "FAIL";}
            else if(ram_flags_glob[1])       {ram_verdict = "PASS";}
            else                             {ram_verdict = "INCONCLUSIVE(opaque_external_mg_solver)";}
        } else {
            ram_verdict = "INCONCLUSIVE(missing_meminfo)";
        }

        printf("\n==================== [ML_WS_CENSUS] Whole-State Diagnostic Summary (%s) ====================\n", tag);
        printf("[ML_WS_CENSUS] selfcheck: sampled_state_byte_exact=%d mono_ok=%d inf_ctrl=%d cap_ctrl=%d (PASS=%d)\n",
               g_ws.sc_byte_exact, g_ws.sc_mono_ok, g_ws.sc_inf_ctrl, g_ws.sc_cap_ctrl,
               (g_ws.sc_byte_exact && g_ws.sc_mono_ok && g_ws.sc_inf_ctrl && g_ws.sc_cap_ctrl) ? 1 : 0);
        printf("[ML_WS_CENSUS] steps: total=%lld full=%lld sub=%lld | exIO_wall=%.3fs (subtracts CPU_SNAPSHOT; includes periodic restarts) full=%.3fs (%.1f%%) sub=%.3fs (%.1f%%) | C_top=%.4fs C_sub=%.4fs | census_self=%.3fs\n",
               g_ws.n_steps_total, g_ws.n_full_steps, g_ws.n_sub_steps,
               g_ws.total_wall_s, g_ws.full_wall_s, 100.0 * g_ws.full_wall_s * inv_w,
               g_ws.sub_wall_s, 100.0 * g_ws.sub_wall_s * inv_w, c_top, c_sub, g_ws.census_self_wall_s);
        printf("[ML_WS_CENSUS] ram_gate: DeltaRAM_node=%.2f GiB (3x[P=%.2f + CellP=%.2f + Ext=%.2f] + Scratch=%.2f) MemAvail_min=%.2f GiB ratio=%.4f valid=%d complete=%d (%s <= 0.70)\n",
               ram_max_glob[0] / gib, ram_max_glob[2] / gib, ram_max_glob[3] / gib,
               ram_max_glob[4] / gib, ram_max_glob[5] / gib,
               (ram_flags_glob[0] && mem_min_glob < 1.0e29) ? (mem_min_glob / gib) : 0.0,
               ram_max_glob[1], ram_flags_glob[0], ram_flags_glob[1], ram_verdict);

        printf("[ML_WS_CENSUS] bins (HighestActiveTimeBin -> steps / exIO_wall_s / %%wall):\n");
        for(int b = TIMEBINS - 1; b >= 0; --b) {
            if(g_ws.bin_steps[b] > 0) {
                printf("  bin=%2d: steps=%6lld wall=%8.3fs (%5.1f%%)\n",
                       b, g_ws.bin_steps[b], g_ws.bin_wall_s[b], 100.0 * g_ws.bin_wall_s[b] * inv_w);
            }
        }

        /* Window wall f_wall_win covers (t0, t1] including endpoint full step at t1;
         * S_pred_1p1Ctop models replacing each admitted window with 1.10*C_top (1 endpoint + 10% ckpt/adv). */
        printf("[ML_WS_CENSUS] full_box_macro_admission (sync full-box (t0, t0+K*dti_top]; S_pred assumes 1.10*C_top/window):\n");
        for(int k = 0; k < WS_NK; ++k) {
            const int K = WS_K_VALS[k];
            const double f_win = g_ws.win_wall_s[k] * inv_w;
            const double f_end = g_ws.endpoint_full_wall_s[k] * inv_w;
            double s_pred_optim = 1.0;
            if(g_ws.n_win_admitted[k] > 0 && g_ws.total_wall_s > 0.0 && c_top > 0.0) {
                const double t_ml_optim = (g_ws.total_wall_s - g_ws.win_wall_s[k])
                                        + (double)g_ws.n_win_admitted[k] * (1.10 * c_top);
                if(t_ml_optim > 0.0) {s_pred_optim = g_ws.total_wall_s / t_ml_optim;}
            }
            printf("  K=%2d: admitted=%4lld f_wall_win=%.3f (%.1f%%) f_wall_endpt=%.3f | fail(align=%lld nextout=%lld disp=%lld pm=%lld ovf=%lld) | S_pred_1p1Ctop=%.2fx\n",
                   K, g_ws.n_win_admitted[k], f_win, 100.0 * f_win, f_end,
                   g_ws.n_fail_align[k], g_ws.n_fail_nextout[k], g_ws.n_fail_disp[k],
                   g_ws.n_fail_pm[k], g_ws.n_fail_overflow[k], s_pred_optim);
        }

        const long long n_all    = glob[0];
        const long long n_gas    = glob[1];
        const long long n_dmstar = glob[2];
        const long long n_sink   = glob[3];
        const long long *u_all   = glob + 4;
        const long long *u_gas   = u_all + ML_TS_LIM_COUNT;
        const long long *u_dm    = u_gas + ML_TS_LIM_COUNT;
        const long long *u_sink  = u_dm  + ML_TS_LIM_COUNT;
        const long long *c_all   = u_sink + ML_TS_LIM_COUNT;
        const long long hit_max  = c_all[ML_TS_LIM_COUNT + 0];
        const long long hit_disp = c_all[ML_TS_LIM_COUNT + 1];
        const long long hit_min  = c_all[ML_TS_LIM_COUNT + 2];
        const long long *hr_u    = c_all + ML_TS_LIM_COUNT + 3;
        const long long *hr_v    = hr_u + 4;

        auto pct = [](long long a, long long b) -> double { return (b > 0) ? (100.0 * (double)a / (double)b) : 0.0; };
        printf("[ML_WS_CENSUS] limiters (post-assign sampled full=%d sub=%d | N_all=%lld N_gas=%lld N_dmstar=%lld N_sink=%lld):\n",
               g_ws.n_sampled_full, g_ws.n_sampled_sub, n_all, n_gas, n_dmstar, n_sink);
        printf("  capped_flags: hit_MaxSizeTimestep=%.2f%% hit_dt_disp=%.2f%% hit_MinFloor=%.2f%%\n",
               pct(hit_max, n_all), pct(hit_disp, n_all), pct(hit_min, n_all));
        printf("  headroom_vs_actual: uncap(>=2x:%.1f%% >=4x:%.1f%% >=8x:%.1f%% >=16x:%.1f%%) | uncov(>=2x:%.1f%% >=4x:%.1f%% >=8x:%.1f%% >=16x:%.1f%%)\n",
               pct(hr_u[0], n_all), pct(hr_u[1], n_all), pct(hr_u[2], n_all), pct(hr_u[3], n_all),
               pct(hr_v[0], n_all), pct(hr_v[1], n_all), pct(hr_v[2], n_all), pct(hr_v[3], n_all));
        for(int id = 0; id < ML_TS_LIM_COUNT; ++id) {
            if(u_all[id] > 0 || c_all[id] > 0) {
                printf("  lim[%d %-11s]: uncap_all=%5.1f%% (gas=%5.1f%% dm/st=%5.1f%% sink=%5.1f%%) | cap_all=%5.1f%%\n",
                       id, lim_name(id),
                       pct(u_all[id], n_all), pct(u_gas[id], n_gas),
                       pct(u_dm[id], n_dmstar), pct(u_sink[id], n_sink),
                       pct(c_all[id], n_all));
            }
        }
        printf("========================================================================================\n");
        fflush(stdout);
    }
}

} /* anonymous namespace */

void ml_whole_state_set_mode(int mode)
{
    if(mode < 0 || mode > 3) {
        if(ThisTask == 0) {
            printf("WARNING: invalid MLWholeStateMode=%d (expected 0..3); clamping to 0 (OFF).\n", mode);
            fflush(stdout);
        }
        mode = 0;
    }
    g_ml_whole_state_mode_param = mode;
}

int ml_whole_state_get_mode(void)
{
    return g_ml_whole_state_mode_param;
}

void ml_whole_state_census_after_drift(void)
{
    if(g_ml_whole_state_mode_param != 1) {return;}

    const double now    = MPI_Wtime();
    const double io_now = current_snapshot_io_cum();

    /* Charge [end_find_timesteps(n-1), after_drift(n)] (opening kick + drift minus CPU_SNAPSHOT)
     * strictly to step n-1 before starting step n's compute timer. */
    if(g_ws.initialized && g_ws.have_post_ts) {
        const double raw_dt = (now > g_ws.post_ts_wtime) ? (now - g_ws.post_ts_wtime) : 0.0;
        const double io_dt  = (io_now > g_ws.post_ts_io) ? (io_now - g_ws.post_ts_io) : 0.0;
        const double exio   = (raw_dt > io_dt) ? (raw_dt - io_dt) : 0.0;
        charge_step_wall(exio, g_ws.prev_was_full, g_ws.prev_hab, g_ws.prev_in_win, g_ws.prev_win_end);
    }

    g_ws.step_begin_wtime = now;
    g_ws.step_begin_io    = io_now;
    g_ws.have_step_begin  = true;
}

void ml_whole_state_census_record_step(double dt_disp, int pm_synced_at_t0)
{
    if(g_ml_whole_state_mode_param != 1) {return;}

    const double now    = MPI_Wtime();
    const double io_now = current_snapshot_io_cum();

    if(!g_ws.initialized) {
        g_ws.initialized = true;
        g_ws.finalized   = false;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &g_ws.node_comm);
        if(g_ws.node_comm != MPI_COMM_NULL) {
            MPI_Comm_rank(g_ws.node_comm, &g_ws.node_rank);
            MPI_Comm_size(g_ws.node_comm, &g_ws.node_size);
        }
        update_node_ram_gate();
    }

    /* Run one-time sampled final-state byte-exact + monotonicity + +inf positive-control self-check
     * on the first step outside IO_GRADUAL_SNAPSHOT_RESTART's step-0 ramp so the full body executes. */
    const bool in_gradual_ramp =
#ifdef IO_GRADUAL_SNAPSHOT_RESTART
        (RestartFlag == 2 && All.Ti_Current == 0);
#else
        false;
#endif
    if(!g_ws.selfcheck_ran && !in_gradual_ramp) {
        int loc_be = 0, loc_mono = 0, loc_inf = 0, loc_cap = 0;
        (void)gizmo_timestep_policy_selfcheck_host(&loc_be, &loc_mono, &loc_inf, &loc_cap);
        int loc_sc[4] = {loc_be, loc_mono, loc_inf, loc_cap};
        int glob_sc[4] = {0, 0, 0, 0};
        MPI_Allreduce(loc_sc, glob_sc, 4, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        g_ws.selfcheck_ran = 1;
        g_ws.sc_byte_exact = glob_sc[0];
        g_ws.sc_mono_ok    = glob_sc[1];
        g_ws.sc_inf_ctrl   = glob_sc[2];
        g_ws.sc_cap_ctrl   = glob_sc[3];
        if(ThisTask == 0) {
            printf("[ML_WS_CENSUS] selfcheck: sampled_state_byte_exact=%d mono_ok=%d inf_ctrl=%d cap_ctrl=%d node_ranks=%d (Ti=%lld)\n",
                   g_ws.sc_byte_exact, g_ws.sc_mono_ok, g_ws.sc_inf_ctrl, g_ws.sc_cap_ctrl,
                   g_ws.node_size, (long long)All.Ti_Current);
            fflush(stdout);
        }
    }

    const int is_full = (Flag_FullStep != 0) ? 1 : 0;
    const int hab     = All.HighestActiveTimeBin;
    g_ws.n_steps_total++;
    if(is_full) {g_ws.n_full_steps++;}
    else        {g_ws.n_sub_steps++;}
    if(hab >= 0 && hab < TIMEBINS) {g_ws.bin_steps[hab]++;}

    /* Periodically refresh node-local incremental RAM gate on full steps */
    const bool do_periodic_collective = (is_full && (g_ws.n_full_steps <= 3 || (g_ws.n_full_steps % 10) == 0));
    if(do_periodic_collective) {
        update_node_ram_gate();
    }

    /* Largest power-of-two integer step <= dt_disp / Timebase_interval */
    integertime dti_disp_limit = TIMEBASE;
    if(All.Timebase_interval > 0.0 && std::isfinite(dt_disp)) {
        const double max_ticks = dt_disp / All.Timebase_interval;
        while(dti_disp_limit > 1 && (double)dti_disp_limit > max_ticks) {dti_disp_limit >>= 1;}
    }

    const int top_bin = All.HighestOccupiedTimeBin;
    const integertime dti_top = (top_bin > 0 && top_bin < TIMEBINS)
                              ? GET_INTEGERTIME_FROM_TIMEBIN(top_bin) : 0;

    /* 1. Compute phase [after_drift(n), end_find_timesteps(n)] belongs to any window
     *    covering (t_prev, All.Ti_Current], i.e., All.Ti_Current <= win_end_ti[k]. */
    int compute_in_win[WS_NK]  = {0, 0, 0, 0, 0};
    int compute_win_end[WS_NK] = {0, 0, 0, 0, 0};
    for(int k = 0; k < WS_NK; ++k) {
        if(g_ws.win_end_ti[k] > 0 && All.Ti_Current <= g_ws.win_end_ti[k]) {
            compute_in_win[k] = 1;
            if(is_full && All.Ti_Current == g_ws.win_end_ti[k]) {
                compute_win_end[k] = 1; /* endpoint full step closing the macro-window */
            }
        }
    }
    if(g_ws.have_step_begin) {
        const double raw_dt = (now > g_ws.step_begin_wtime) ? (now - g_ws.step_begin_wtime) : 0.0;
        const double io_dt  = (io_now > g_ws.step_begin_io) ? (io_now - g_ws.step_begin_io) : 0.0;
        const double exio   = (raw_dt > io_dt) ? (raw_dt - io_dt) : 0.0;
        charge_step_wall(exio, is_full, hab, compute_in_win, compute_win_end);
    }

    /* 2. Close any window that ended at All.Ti_Current, then test synchronized full-box
     *    macro-window admission for the outgoing interval (All.Ti_Current, All.Ti_Current + K*dti_top]. */
    int outgoing_in_win[WS_NK] = {0, 0, 0, 0, 0};
    for(int k = 0; k < WS_NK; ++k) {
        if(g_ws.win_end_ti[k] > 0 && All.Ti_Current < g_ws.win_end_ti[k]) {
            outgoing_in_win[k] = 1;
            continue;
        }
        g_ws.win_end_ti[k] = -1;
        if(!is_full || dti_top <= 0) {continue;}

        const integertime K = (integertime)WS_K_VALS[k];
        if(dti_top > TIMEBASE / K) {
            g_ws.n_fail_overflow[k]++;
            continue;
        }
        const integertime dti_macro = K * dti_top;
        const integertime t1        = All.Ti_Current + dti_macro;
        const bool ok_align   = (dti_macro > 0) && ((All.Ti_Current % dti_macro) == 0);
        const bool ok_nextout = (t1 < All.Ti_nextoutput) && (t1 <= TIMEBASE);
        const bool ok_disp    = (dti_macro <= dti_disp_limit);
        const bool ok_pm      = (pm_synced_at_t0 != 0);

        if(ok_align && ok_nextout && ok_disp && ok_pm) {
            g_ws.win_end_ti[k] = t1;
            outgoing_in_win[k] = 1;
            g_ws.n_win_admitted[k]++;
        } else {
            if(!ok_align)   {g_ws.n_fail_align[k]++;}
            if(!ok_nextout) {g_ws.n_fail_nextout[k]++;}
            if(!ok_disp)    {g_ws.n_fail_disp[k]++;}
            if(!ok_pm)      {g_ws.n_fail_pm[k]++;}
        }
    }

    /* Bounded zero-mutation post-assignment limiter sampling (globally synchronized decision) */
    bool did_sample = false;
    if(!in_gradual_ramp) {
        if(is_full && g_ws.n_sampled_full < WS_MAX_SAMPLE_FULL) {
            sample_active_limiters(dt_disp);
            g_ws.n_sampled_full++;
            did_sample = true;
        } else if(!is_full && g_ws.n_sampled_sub < WS_MAX_SAMPLE_SUB && (g_ws.n_sub_steps % 10) == 1) {
            sample_active_limiters(dt_disp);
            g_ws.n_sampled_sub++;
            did_sample = true;
        }
    }
    if(did_sample) {
        /* Equalize per-rank sampling latency so rank skew does not leak into outgoing wall span */
        MPI_Barrier(MPI_COMM_WORLD);
    }

    /* Emit rank-0 full-step progress line (0 extra MPI) and periodic collective report so
     * wall-killed runs preserve complete measurements. */
    if(is_full && ThisTask == 0 && !do_periodic_collective) {
        const double inv_w = (g_ws.total_wall_s > 0.0) ? (1.0 / g_ws.total_wall_s) : 0.0;
        const double c_top = (g_ws.n_full_steps > 0) ? (g_ws.full_wall_s / (double)g_ws.n_full_steps) : 0.0;
        printf("[ML_WS_CENSUS] progress: step=%lld full=%lld sub=%lld wall=%.2fs full=%.1f%% C_top=%.4fs K2=%lld(%.1f%%) K4=%lld(%.1f%%) K8=%lld(%.1f%%) K16=%lld(%.1f%%)\n",
               g_ws.n_steps_total, g_ws.n_full_steps, g_ws.n_sub_steps,
               g_ws.total_wall_s, 100.0 * g_ws.full_wall_s * inv_w, c_top,
               g_ws.n_win_admitted[0], 100.0 * g_ws.win_wall_s[0] * inv_w,
               g_ws.n_win_admitted[1], 100.0 * g_ws.win_wall_s[1] * inv_w,
               g_ws.n_win_admitted[2], 100.0 * g_ws.win_wall_s[2] * inv_w,
               g_ws.n_win_admitted[3], 100.0 * g_ws.win_wall_s[3] * inv_w);
        fflush(stdout);
    }
    if(do_periodic_collective) {
        emit_census_report("periodic");
    }

    g_ws.prev_was_full = is_full;
    g_ws.prev_hab      = hab;
    for(int k = 0; k < WS_NK; ++k) {
        g_ws.prev_in_win[k]  = outgoing_in_win[k];
        g_ws.prev_win_end[k] = 0;
    }
    const double after_census = MPI_Wtime();
    if(after_census > now) {g_ws.census_self_wall_s += (after_census - now);}
    g_ws.post_ts_wtime = after_census; /* exclude census overhead from outgoing kick+drift span */
    g_ws.post_ts_io    = current_snapshot_io_cum();
    g_ws.have_post_ts  = true;
}

void ml_whole_state_census_finalize(void)
{
    if(!g_ws.initialized || g_ws.finalized) {return;}
    g_ws.finalized = true;

    int mpi_init = 0, mpi_fin = 0;
    MPI_Initialized(&mpi_init);
    MPI_Finalized(&mpi_fin);
    if(!mpi_init || mpi_fin) {return;}

    emit_census_report("final");

    if(g_ws.node_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&g_ws.node_comm);
        g_ws.node_comm = MPI_COMM_NULL;
    }
}

#endif /* ML_NEURAL_POTENTIAL */
