/* ============================================================================
 * GIZMO-ML Stage 3B-v0: KETJU-Contract Distributed Multi-Region Flow-Map Audit
 * (`src/ml/ml_dist_flow_audit.h`, included by `src/ml/ml_superstep.cc`)
 *
 * Strictly passive, read-only measurement & Engine 1 idle-GPU calibration slice
 * implementing Stage 3B Rev 2 (`OPEN_gizmo_ml_stage3b_distributed_design.md`)
 * following unanimous Claude + Codex 0th-order critiques:
 *   - Exact KETJU kick-drift-kick phase boundaries:
 *       open  at t_0 = end of do_first_halfstep_kick()  (post-opening half-kick)
 *       close at t_1 = before do_second_halfstep_kick() (pre-closing half-kick)
 *   - Zero writes to P[], CellP[], or TimeBin[] (100% native physics; honest NO-OP)
 *   - 100% GPU-resident HBM3e gather on GPU builds (ZERO host HMM faults on P/CellP!)
 *   - O(N_active) only (ZERO NumPart scans)
 *   - Comoving drift/gravkick factors (get_drift_factor_undilated / get_gravkick_factor)
 *   - Uniform owner_rank = 0 across all MPI ranks + collective Engine 1 publication
 *   - Strict window-level holdout (never particle-level leakage inside one window)
 * ============================================================================ */

#ifndef GIZMO_ML_DIST_FLOW_AUDIT_H
#define GIZMO_ML_DIST_FLOW_AUDIT_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <mpi.h>
#include <vector>
#include <algorithm>
#include <chrono>
#include <type_traits>
#include "ml_engine.h"
#include "ml_deploy_engine.h"

namespace ml_dist_audit {

constexpr int ML_DA_NUM_JMPS      = 4;     /* jmp = 1, 2, 3, 4 (2x, 4x, 8x, 16x step collapse) */
constexpr int ML_DA_SAMPLE_CAP    = 256;   /* max sampled members per rank per window (~1024 across 4 ranks) */
constexpr int ML_DA_COOLDOWN_STEP = 32;    /* min sync points between passive captures per jmp */

constexpr int ML_DA_KIN_IN        = 10;    /* [|v|/vs, |a|*dt/vs, a_par*dt/vs, a_perp*dt/vs, log(dt/dt_i), log(h/r_sc), is_gas, cs/vs, |divv|*dt, jmp/4] */
constexpr int ML_DA_KIN_H         = 24;
constexpr int ML_DA_KIN_OUT       = 6;     /* [dx_e1, dx_e2, dx_e3]/h, [dv_e1, dv_e2, dv_e3]/vs */
constexpr int ML_DA_KIN_STRIDE    = ML_DA_KIN_IN + ML_DA_KIN_OUT + 1; /* 17 (in + out + weight) <= 32 */

struct DaSampleOpen {
    MlParticleKey key{};
    int           slot_hint = -1;
    int           ptype     = 0;
    double        x0[3]     = {0.0, 0.0, 0.0};
    double        v0[3]     = {0.0, 0.0, 0.0}; /* post-opening-half-kick velocity v_{1/2}(t_0) */
    double        a0[3]     = {0.0, 0.0, 0.0}; /* total opening acceleration (grav + pm + hydro) */
    double        e1[3]     = {1.0, 0.0, 0.0};
    double        e2[3]     = {0.0, 1.0, 0.0};
    double        e3[3]     = {0.0, 0.0, 1.0};
    double        h_len     = 1.0;
    double        dt_loc    = 1.0;
    double        cs0       = 0.0;
    double        divv0     = 0.0;
    double        u0        = 0.0;
    double        ne0       = 0.0;
    double        feat[ML_DA_KIN_IN] = {0.0};
};

struct DaGpuOpenPod {
    uint64_t id, id_child, id_gen;
    int      slot_hint, ptype, valid, has_ev;
    double   x0[3], v0[3], a0[3];
    double   h_len, dt_loc, cs0, divv0, u0, ne0;
};

struct DaGpuClosePod {
    uint64_t id, id_child, id_gen;
    int      ptype, valid, has_ev;
    double   x1[3], v1[3], u1;
};

struct DaGpuKeyIdx {
    uint64_t id, id_child, id_gen;
    int      idx;
};

struct DaJmpSlot {
    bool      active            = false;
    int       jmp               = 1;
    int       b_cut             = 0;
    int64_t   ti_beg            = 0;
    int64_t   ti_end            = 0;
    long long open_decomps      = 0;
    long long open_rearrs       = 0;
    int       open_step         = -100000;
    int       open_tier_a_clean = 1;
    double    df_w              = 0.0;
    double    gk_w              = 0.0;
    double    dt_phys           = 0.0;
    double    v_scale           = 1.0;
    double    r_scale           = 1.0;
    long long glob_omega        = 0;
    long long max_rank_omega    = 0;
    std::vector<DaSampleOpen> samples;

    long long n_wins            = 0;
    long long n_tier_a_clean    = 0;
    long long n_decomp_inside   = 0;
    long long n_sampled_tot     = 0;
    long long n_survived_tot    = 0;
    long long max_omega_seen    = 0;
    long long max_rank_seen     = 0;
    std::vector<double> err_x_base;
    std::vector<double> err_v_base;
    std::vector<double> err_u_base;
    std::vector<double> err_x_ml;
    std::vector<double> err_v_ml;
    long long n_ml_eval_wins    = 0;
    long long n_train_sub       = 0;

    std::vector<double> train_rows;
    int                 train_n_rows = 0;
};

struct DaCtx {
    bool      inited          = false;
    int       op_kin_id       = -1;
    double    overhead_ms_tot = 0.0;
    DaJmpSlot slots[ML_DA_NUM_JMPS];
};

static DaCtx g_da_ctx;

static inline void da_build_orthonormal_frame(const double v[3], const double a[3],
                                              double e1[3], double e2[3], double e3[3])
{
    const double vn = sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    const double an = sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
    if(vn > 1.0e-30) {
        e1[0] = v[0] / vn; e1[1] = v[1] / vn; e1[2] = v[2] / vn;
    } else if(an > 1.0e-30) {
        e1[0] = a[0] / an; e1[1] = a[1] / an; e1[2] = a[2] / an;
    } else {
        e1[0] = 1.0; e1[1] = 0.0; e1[2] = 0.0;
    }
    const double a_dot = a[0]*e1[0] + a[1]*e1[1] + a[2]*e1[2];
    double u2[3] = {a[0] - a_dot*e1[0], a[1] - a_dot*e1[1], a[2] - a_dot*e1[2]};
    double u2n = sqrt(u2[0]*u2[0] + u2[1]*u2[1] + u2[2]*u2[2]);
    if(u2n <= 1.0e-12 * std::max(1.0, an)) {
        const double ax = fabs(e1[0]), ay = fabs(e1[1]), az = fabs(e1[2]);
        double ref[3] = {0.0, 0.0, 0.0};
        if(ax <= ay && ax <= az) {ref[0] = 1.0;}
        else if(ay <= az)        {ref[1] = 1.0;}
        else                     {ref[2] = 1.0;}
        const double rd = ref[0]*e1[0] + ref[1]*e1[1] + ref[2]*e1[2];
        u2[0] = ref[0] - rd*e1[0]; u2[1] = ref[1] - rd*e1[1]; u2[2] = ref[2] - rd*e1[2];
        u2n = sqrt(u2[0]*u2[0] + u2[1]*u2[1] + u2[2]*u2[2]);
    }
    if(u2n > 1.0e-30) {
        e2[0] = u2[0] / u2n; e2[1] = u2[1] / u2n; e2[2] = u2[2] / u2n;
    } else {
        e2[0] = 0.0; e2[1] = 1.0; e2[2] = 0.0;
    }
    e3[0] = e1[1]*e2[2] - e1[2]*e2[1];
    e3[1] = e1[2]*e2[0] - e1[0]*e2[2];
    e3[2] = e1[0]*e2[1] - e1[1]*e2[0];
}

static inline double da_quantile(std::vector<double> &v, double q)
{
    if(v.empty()) {return -1.0;}
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1u, (size_t)floor(q * (double)(v.size() - 1u)));
    return v[idx];
}

static inline void da_eval_mlp_host(const double *p, const double xin[ML_DA_KIN_IN], double yout[ML_DA_KIN_OUT])
{
    double h0[ML_DA_KIN_H], h1[ML_DA_KIN_H];
    const double *w0 = p;
    const double *b0 = w0 + ML_DA_KIN_H * ML_DA_KIN_IN;
    for(int o = 0; o < ML_DA_KIN_H; o++) {
        double s = b0[o];
        const double *r = w0 + o * ML_DA_KIN_IN;
        for(int k = 0; k < ML_DA_KIN_IN; k++) {s += r[k] * xin[k];}
        h0[o] = tanh(s);
    }
    const double *w1 = b0 + ML_DA_KIN_H;
    const double *b1 = w1 + ML_DA_KIN_H * ML_DA_KIN_H;
    for(int o = 0; o < ML_DA_KIN_H; o++) {
        double s = b1[o];
        const double *r = w1 + o * ML_DA_KIN_H;
        for(int k = 0; k < ML_DA_KIN_H; k++) {s += r[k] * h0[k];}
        h1[o] = tanh(s);
    }
    const double *w2 = b1 + ML_DA_KIN_H;
    const double *b2 = w2 + ML_DA_KIN_OUT * ML_DA_KIN_H;
    for(int o = 0; o < ML_DA_KIN_OUT; o++) {
        double s = b2[o];
        const double *r = w2 + o * ML_DA_KIN_H;
        for(int k = 0; k < ML_DA_KIN_H; k++) {s += r[k] * h1[k];}
        yout[o] = s;
    }
}

static inline void da_init_if_needed(void)
{
    if(g_da_ctx.inited) {return;}
    g_da_ctx.inited = true;
    for(int s = 0; s < ML_DA_NUM_JMPS; s++) {
        g_da_ctx.slots[s] = DaJmpSlot{};
        g_da_ctx.slots[s].jmp = s + 1;
    }
    MlOperatorSpec sp{};
    std::snprintf(sp.name, sizeof(sp.name), "%s", "dist_kin_audit");
    sp.n_slots = ML_DA_NUM_JMPS;
    sp.sample_stride = ML_DA_KIN_STRIDE;
    sp.topology_invariant = 1;
    sp.arch.in_dim = ML_DA_KIN_IN;
    sp.arch.raw_out_dim = ML_DA_KIN_OUT;
    sp.arch.val_target_dim = ML_DA_KIN_OUT;
    sp.arch.grad_target_dim = 0;
    sp.arch.n_layers = 3;
    sp.arch.head_kind = ML_HEAD_VECTOR;
    sp.arch.layers[0] = {ML_LAYER_DENSE, ML_DA_KIN_IN, ML_DA_KIN_H,  ML_ACT_TANH,   0u, 0u, 0u, 0u};
    sp.arch.layers[1] = {ML_LAYER_DENSE, ML_DA_KIN_H,  ML_DA_KIN_H,  ML_ACT_TANH,   0u, 0u, 0u, 0u};
    sp.arch.layers[2] = {ML_LAYER_DENSE, ML_DA_KIN_H,  ML_DA_KIN_OUT, ML_ACT_LINEAR, 0u, 0u, 0u, 0u};
    sp.loss.loss_kind = ML_LOSS_HUBER_ABS;
    sp.loss.huber_delta = 0.25;
    sp.loss.rel_floor = 0.1;
    sp.loss.val_weight = 1.0;
    sp.loss.grad_weight = 0.0;
    sp.opt.opt_kind = ML_OPT_ADAM;
    sp.opt.lr = 3.0e-3;
    sp.opt.weight_decay = 1.0e-5;
    sp.opt.grad_clip = 5.0;
    sp.gate.tol_med = 0.50;
    sp.gate.tol_p95 = 1.50;
    sp.gate.tol_max = 5.00;
    sp.gate.min_samples_per_param = 0.1;
    sp.gate.ood_pad_frac = 0.25;
    g_da_ctx.op_kin_id = ml_engine_register_operator(sp, false);
    if(g_da_ctx.op_kin_id >= 0) {
        /* Uniform owner_rank = 0 across ALL ranks (mandatory for ml_registry_owner_digest_matches!) */
        for(int s = 0; s < ML_DA_NUM_JMPS; s++) {
            (void)ml_engine_set_slot_owner(g_da_ctx.op_kin_id, s, 0);
        }
    }
}

#ifndef GIZMO_ML_STANDALONE_TEST
KOKKOS_INLINE_FUNCTION
static int da_particle_has_discrete_event_dev(int i, int n_p, int n_g,
                                              const struct particle_data *kp,
                                              const struct gas_cell_data *kc)
{
    if(i < 0 || i >= n_p || !((double)kp[i].Mass > 0.0)) {return 0;}
    if(kp[i].wakeup != 0) {return 1;}
    if(kp[i].Type == 0 && i < n_g) {
#ifdef GALSF
        if((double)kc[i].Sfr > 0.0) {return 1;}
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_HIIHEATING)
        if((double)kc[i].DelayTimeHII > 0.0) {return 1;}
#endif
#ifdef SINK_THERMALFEEDBACK
        if((double)kc[i].Injected_Sink_Energy != 0.0) {return 1;}
#endif
    }
#ifdef SINK_PARTICLES
    if(kp[i].Type == 5) {
        if(kp[i].SwallowID != 0) {return 1;}
    }
#endif
    (void)kc;
    return 0;
}

static inline void da_wrap_delta(double &dx, double &dy, double &dz)
{
#ifdef BOX_PERIODIC
    NEAREST_XYZ(dx, dy, dz, -1);
#else
    (void)dx; (void)dy; (void)dz;
#endif
}

static inline bool da_use_gpu_path(void)
{
    return (!std::is_same<Kokkos::DefaultExecutionSpace::memory_space, Kokkos::HostSpace>::value &&
            gizmo_particle_storage_device_reads_in_place() && NumPart >= 1024);
}

/* Exact KETJU opening phase: called right after do_first_halfstep_kick(). */
static inline void ml_dist_audit_after_opening_kick(int ss_mode, bool primary_window_active)
{
    if(ss_mode <= 0 || primary_window_active || All.NumCurrentTiStep <= 0) {return;}
    const auto t0_clk = std::chrono::steady_clock::now();
    da_init_if_needed();

    long long loc_tb[TIMEBINS] = {0}, glob_tb[TIMEBINS] = {0};
    for(int b = 0; b < TIMEBINS; b++) {loc_tb[b] = (long long)TimeBinCount[b];}
    MPI_Allreduce(loc_tb, glob_tb, TIMEBINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    int b_min_occ = -1, b_max_occ = -1;
    for(int b = 1; b < TIMEBINS; b++) {
        if(glob_tb[b] > 0) {
            if(b_min_occ < 0) {b_min_occ = b;}
            b_max_occ = b;
        }
    }
    if(b_min_occ < 0 || b_max_occ <= b_min_occ) {return;}
    const int64_t ti_now = (int64_t)All.Ti_Current;
    const int n_act = (int)ActiveParticleList.size();
    int max_n_act_g = 0;
    MPI_Allreduce(&n_act, &max_n_act_g, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(max_n_act_g <= 0 || max_n_act_g > 524288) {return;}

    bool any_due = false;
    int  cand_bcut[ML_DA_NUM_JMPS] = {-1, -1, -1, -1};
    long long cand_glob_om[ML_DA_NUM_JMPS] = {0};
    for(int s = 0; s < ML_DA_NUM_JMPS; s++) {
        DaJmpSlot &sl = g_da_ctx.slots[s];
        if(sl.active) {continue;}
        if((All.NumCurrentTiStep - sl.open_step) < ML_DA_COOLDOWN_STEP) {continue;}
        const int bc = b_min_occ + sl.jmp;
        if(bc >= b_max_occ || bc >= TIMEBINS - 1) {continue;}
        const int64_t dti = (int64_t)GET_INTEGERTIME_FROM_TIMEBIN(bc);
        if(dti <= 0 || (ti_now % dti) != 0) {continue;}
        if(ti_now + dti >= (int64_t)TIMEBASE) {continue;}
#ifdef PMGRID
        if(All.PM_Ti_endstep > ti_now && ti_now + dti > (int64_t)All.PM_Ti_endstep) {continue;}
#endif
        long long n_om = 0;
        for(int b = 1; b < bc; b++) {n_om += glob_tb[b];}
        if(n_om < 16LL) {continue;}
        cand_bcut[s] = bc;
        cand_glob_om[s] = n_om;
        any_due = true;
    }
    if(!any_due) {return;}

    long long cur_dec = 0, cur_rr = 0;
    ghost_exchange_topology_stamp(&cur_dec, &cur_rr);

    const bool use_gpu = da_use_gpu_path();
    int *d_act = nullptr;
    if(use_gpu && n_act > 0) {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        const Kokkos::DefaultExecutionSpace ex{};
        d_act = (int *)gizmo_gpu_alloc_device((size_t)n_act * sizeof(int), "ml_da_act");
        if(d_act) {
            Kokkos::deep_copy(ex,
                Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_act, (size_t)n_act),
                Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(ActiveParticleList.data(), (size_t)n_act));
            ex.fence("ml_da_act_h2d");
        }
    }
    struct DaDevFree { int **p; ~DaDevFree() { if(*p) { gizmo_gpu_free_device(*p); *p = nullptr; } } } act_guard{&d_act};

    for(int s = 0; s < ML_DA_NUM_JMPS; s++) {
        const int bc = cand_bcut[s];
        if(bc < 0) {continue;}
        DaJmpSlot &sl = g_da_ctx.slots[s];
        const int64_t dti = (int64_t)GET_INTEGERTIME_FROM_TIMEBIN(bc);
        const int64_t ti_end = ti_now + dti;

        const double df_w = (All.ComovingIntegrationOn != 0)
                          ? (double)get_drift_factor_undilated((integertime)ti_now, (integertime)ti_end)
                          : ((double)dti * All.Timebase_interval);
        const double gk_w = (All.ComovingIntegrationOn != 0)
                          ? (double)get_gravkick_factor((integertime)ti_now, (integertime)ti_end, -1, 0)
                          : ((double)dti * All.Timebase_interval);
        const double dt_phys = (All.ComovingIntegrationOn != 0 && All.cf_hubble_a > 0.0)
                             ? (((double)dti * All.Timebase_interval) / (double)All.cf_hubble_a)
                             : ((double)dti * All.Timebase_interval);
        if(!(df_w > 0.0) || !(dt_phys > 0.0) || !std::isfinite(df_w) || !std::isfinite(gk_w)) {continue;}

        long long loc_om = 0;
        int loc_ev = 0;
        double loc_mom[3] = {0.0, 0.0, 0.0};
        if(use_gpu && d_act && n_act > 0) {
            const Kokkos::DefaultExecutionSpace ex{};
            const struct particle_data *kp = P;
            const struct gas_cell_data *kc = CellP;
            const int *da = d_act;
            const int n_p = NumPart, n_g = N_gas;
            Kokkos::parallel_reduce("ml_da_open_stats_gpu", Kokkos::RangePolicy<>(ex, 0, n_act),
                KOKKOS_LAMBDA(const int k, long long &lom, int &lev, double &sv2, double &sh, double &scnt) {
                    const int i = da[k];
                    if(i < 0 || i >= n_p || !((double)kp[i].Mass > 0.0)) {return;}
                    if((int)kp[i].TimeBin >= bc) {return;}
                    lom++;
                    if(da_particle_has_discrete_event_dev(i, n_p, n_g, kp, kc)) {lev = 1;}
                    const double vx = (double)kp[i].Vel[0], vy = (double)kp[i].Vel[1], vz = (double)kp[i].Vel[2];
                    const double hi = (double)ForceSoftening_KernelRadius_P(i, kp);
                    sv2 += vx*vx + vy*vy + vz*vz;
                    sh  += (hi > 1.0e-12) ? hi : 1.0e-12;
                    scnt += 1.0;
                }, Kokkos::Sum<long long>(loc_om), Kokkos::BOr<int>(loc_ev),
                   Kokkos::Sum<double>(loc_mom[0]), Kokkos::Sum<double>(loc_mom[1]), Kokkos::Sum<double>(loc_mom[2]));
            ex.fence("ml_da_open_stats_done");
        } else {
            for(int k = 0; k < n_act; k++) {
                const int i = ActiveParticleList[(size_t)k];
                if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
                if((int)P[i].TimeBin >= bc) {continue;}
                loc_om++;
                if(da_particle_has_discrete_event_dev(i, NumPart, N_gas, P, CellP)) {loc_ev = 1;}
                const double v2 = (double)P[i].Vel[0]*P[i].Vel[0] + (double)P[i].Vel[1]*P[i].Vel[1] + (double)P[i].Vel[2]*P[i].Vel[2];
                const double hi = std::max(1.0e-12, (double)ForceSoftening_KernelRadius(i));
                loc_mom[0] += v2; loc_mom[1] += hi; loc_mom[2] += 1.0;
            }
        }
        long long max_rk_om = 0;
        int glob_ev = 0;
        double glob_mom[3] = {0.0, 0.0, 0.0};
        MPI_Allreduce(&loc_om,  &max_rk_om, 1, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_ev,  &glob_ev,   1, MPI_INT,       MPI_LOR, MPI_COMM_WORLD);
        MPI_Allreduce(loc_mom,  glob_mom,   3, MPI_DOUBLE,    MPI_SUM, MPI_COMM_WORLD);
        if(!(glob_mom[2] >= 8.0)) {continue;}

        const double v_sc = std::max(1.0e-6, sqrt(glob_mom[0] / glob_mom[2]));
        const double r_sc = std::max(1.0e-12, glob_mom[1] / glob_mom[2]);

        sl.samples.clear();
        const int n_take_cap = std::min((int)loc_om, ML_DA_SAMPLE_CAP);
        std::vector<DaGpuOpenPod> pods;
        if(n_take_cap > 0 && use_gpu && d_act && n_act > 0) {
            const Kokkos::DefaultExecutionSpace ex{};
            const int stride = std::max(1, (int)((loc_om + ML_DA_SAMPLE_CAP - 1) / ML_DA_SAMPLE_CAP));
            int *d_pick = (int *)gizmo_gpu_alloc_device((size_t)n_act * sizeof(int), "ml_da_pick");
            DaGpuOpenPod *d_pods = (DaGpuOpenPod *)gizmo_gpu_alloc_device((size_t)ML_DA_SAMPLE_CAP * sizeof(DaGpuOpenPod), "ml_da_op");
            if(d_pick && d_pods) {
                const struct particle_data *kp = P;
                const struct gas_cell_data *kc = CellP;
                const int *da = d_act;
                const int n_p = NumPart, n_g = N_gas;
                const double tb_int = (double)All.Timebase_interval;
                const double cf_hub = (All.ComovingIntegrationOn != 0 && All.cf_hubble_a > 0.0) ? (double)All.cf_hubble_a : 1.0;
                int n_sel = 0;
                Kokkos::parallel_scan("ml_da_pick_scan", Kokkos::RangePolicy<>(ex, 0, n_act),
                    KOKKOS_LAMBDA(const int k, int &upd, const bool final_pass) {
                        const int i = da[k];
                        const int ok = (i >= 0 && i < n_p && ((double)kp[i].Mass > 0.0) && (int)kp[i].TimeBin < bc) ? 1 : 0;
                        if(final_pass && ok) {
                            if((upd % stride) == 0) {
                                const int pos = upd / stride;
                                if(pos < ML_DA_SAMPLE_CAP) {d_pick[pos] = i;}
                            }
                        }
                        upd += ok;
                    }, n_sel);
                const int n_got = std::min(ML_DA_SAMPLE_CAP, (n_sel + stride - 1) / stride);
                if(n_got > 0) {
                    Kokkos::parallel_for("ml_da_open_pack_gpu", Kokkos::RangePolicy<>(ex, 0, n_got),
                        KOKKOS_LAMBDA(const int q) {
                            const int i = d_pick[q];
                            DaGpuOpenPod o{};
                            o.id = (uint64_t)kp[i].ID;
                            o.id_child = (uint64_t)kp[i].ID_child_number;
                            o.id_gen = (uint64_t)kp[i].ID_generation;
                            o.slot_hint = i;
                            o.ptype = (int)kp[i].Type;
                            o.valid = 1;
                            for(int d = 0; d < 3; d++) {
                                o.x0[d] = (double)kp[i].Pos[d];
                                o.v0[d] = (double)kp[i].Vel[d];
                                double acc = (double)kp[i].GravAccel[d];
#ifdef PMGRID
                                acc += (double)kp[i].GravPM[d];
#endif
                                if(kp[i].Type == 0 && i < n_g) {acc += (double)kc[i].HydroAccel[d];}
                                o.a0[d] = acc;
                            }
                            const double hk = (kp[i].Type == 0 && (double)kp[i].KernelRadius > 0.0)
                                            ? (double)kp[i].KernelRadius : (double)ForceSoftening_KernelRadius_P(i, kp);
                            o.h_len = (hk > 1.0e-12) ? hk : 1.0e-12;
                            const int bi = (int)kp[i].TimeBin;
                            const double dti_p = (bi > 0) ? ((double)(1LL << bi) * tb_int / cf_hub) : (tb_int / cf_hub);
                            o.dt_loc = (dti_p > 1.0e-30) ? dti_p : 1.0e-30;
                            if(kp[i].Type == 0 && i < n_g) {
                                o.cs0 = (double)kc[i].effective_soundspeed();
                                o.divv0 = (double)kp[i].Particle_DivVel;
                                const double ui = (double)kc[i].InternalEnergy;
                                o.u0 = (ui > 1.0e-30) ? ui : 1.0e-30;
#ifdef COOLING
                                o.ne0 = (double)kc[i].Ne;
#endif
                            }
                            d_pods[q] = o;
                        });
                    pods.resize((size_t)n_got);
                    Kokkos::deep_copy(ex,
                        Kokkos::View<DaGpuOpenPod*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(pods.data(), (size_t)n_got),
                        Kokkos::View<const DaGpuOpenPod*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_pods, (size_t)n_got));
                    ex.fence("ml_da_open_d2h");
                }
            }
            if(d_pick) {gizmo_gpu_free_device(d_pick);}
            if(d_pods) {gizmo_gpu_free_device(d_pods);}
        } else if(n_take_cap > 0) {
            const int stride = std::max(1, (int)((loc_om + ML_DA_SAMPLE_CAP - 1) / ML_DA_SAMPLE_CAP));
            long long seen = 0;
            for(int k = 0; k < n_act && (int)pods.size() < ML_DA_SAMPLE_CAP; k++) {
                const int i = ActiveParticleList[(size_t)k];
                if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0) || (int)P[i].TimeBin >= bc) {continue;}
                if((seen++ % stride) != 0) {continue;}
                DaGpuOpenPod o{};
                o.id = (uint64_t)P[i].ID; o.id_child = (uint64_t)P[i].ID_child_number; o.id_gen = (uint64_t)P[i].ID_generation;
                o.slot_hint = i; o.ptype = (int)P[i].Type; o.valid = 1;
                for(int d = 0; d < 3; d++) {
                    o.x0[d] = (double)P[i].Pos[d]; o.v0[d] = (double)P[i].Vel[d];
                    double acc = (double)P[i].GravAccel[d];
#ifdef PMGRID
                    acc += (double)P[i].GravPM[d];
#endif
                    if(P[i].Type == 0 && i < N_gas) {acc += (double)CellP[i].HydroAccel[d];}
                    o.a0[d] = acc;
                }
                o.h_len = std::max(1.0e-12, (P[i].Type == 0 && (double)P[i].KernelRadius > 0.0)
                                   ? (double)P[i].KernelRadius : (double)ForceSoftening_KernelRadius(i));
                o.dt_loc = std::max(1.0e-30, (double)get_particle_timestep_in_physical(i, P));
                if(P[i].Type == 0 && i < N_gas) {
                    o.cs0 = (double)CellP[i].effective_soundspeed();
                    o.divv0 = (double)P[i].Particle_DivVel;
                    o.u0 = std::max(1.0e-30, (double)CellP[i].InternalEnergy);
#ifdef COOLING
                    o.ne0 = (double)CellP[i].Ne;
#endif
                }
                pods.push_back(o);
            }
        }

        for(const DaGpuOpenPod &o : pods) {
            if(!o.valid) {continue;}
            DaSampleOpen rec{};
            rec.key.id = o.id; rec.key.id_child = o.id_child; rec.key.id_gen = o.id_gen;
            rec.slot_hint = o.slot_hint; rec.ptype = o.ptype;
            for(int d = 0; d < 3; d++) {rec.x0[d] = o.x0[d]; rec.v0[d] = o.v0[d]; rec.a0[d] = o.a0[d];}
            rec.h_len = o.h_len; rec.dt_loc = o.dt_loc;
            rec.cs0 = o.cs0; rec.divv0 = o.divv0; rec.u0 = o.u0; rec.ne0 = o.ne0;
            da_build_orthonormal_frame(rec.v0, rec.a0, rec.e1, rec.e2, rec.e3);
            const double vn = sqrt(rec.v0[0]*rec.v0[0] + rec.v0[1]*rec.v0[1] + rec.v0[2]*rec.v0[2]);
            const double an = sqrt(rec.a0[0]*rec.a0[0] + rec.a0[1]*rec.a0[1] + rec.a0[2]*rec.a0[2]);
            const double a_par  = rec.a0[0]*rec.e1[0] + rec.a0[1]*rec.e1[1] + rec.a0[2]*rec.e1[2];
            const double a_perp = rec.a0[0]*rec.e2[0] + rec.a0[1]*rec.e2[1] + rec.a0[2]*rec.e2[2];
            rec.feat[0] = tanh(vn / v_sc);
            rec.feat[1] = tanh(an * gk_w / v_sc);
            rec.feat[2] = tanh(a_par * gk_w / v_sc);
            rec.feat[3] = tanh(a_perp * gk_w / v_sc);
            rec.feat[4] = tanh(0.25 * log(std::max(1.0e-6, dt_phys / rec.dt_loc)));
            rec.feat[5] = tanh(0.25 * log(std::max(1.0e-6, rec.h_len / r_sc)));
            rec.feat[6] = (rec.ptype == 0) ? 1.0 : -1.0;
            rec.feat[7] = tanh(rec.cs0 / v_sc);
            rec.feat[8] = tanh(rec.divv0 * dt_phys);
            rec.feat[9] = 0.25 * (double)sl.jmp;
            sl.samples.push_back(rec);
        }

        sl.active            = true;
        sl.b_cut             = bc;
        sl.ti_beg            = ti_now;
        sl.ti_end            = ti_end;
        sl.open_decomps      = cur_dec;
        sl.open_rearrs       = cur_rr;
        sl.open_step         = All.NumCurrentTiStep;
        sl.open_tier_a_clean = (glob_ev == 0) ? 1 : 0;
        sl.df_w              = df_w;
        sl.gk_w              = gk_w;
        sl.dt_phys           = dt_phys;
        sl.v_scale           = v_sc;
        sl.r_scale           = r_sc;
        sl.glob_omega        = cand_glob_om[s];
        sl.max_rank_omega    = max_rk_om;
        if(cand_glob_om[s] > sl.max_omega_seen) {sl.max_omega_seen = cand_glob_om[s];}
        if(max_rk_om > sl.max_rank_seen)        {sl.max_rank_seen  = max_rk_om;}
    }

    g_da_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
}

/* Exact KETJU closing phase: called right before do_second_halfstep_kick(). */
static inline void ml_dist_audit_before_closing_kick(int ss_mode, bool primary_window_active)
{
    if(ss_mode <= 0 || !g_da_ctx.inited) {return;}
    if(primary_window_active) {
        for(int s = 0; s < ML_DA_NUM_JMPS; s++) {
            if(g_da_ctx.slots[s].active) {g_da_ctx.slots[s].active = false; g_da_ctx.slots[s].samples.clear();}
        }
        return;
    }
    const int64_t ti_now = (int64_t)All.Ti_Current;
    bool any_due = false;
    for(int s = 0; s < ML_DA_NUM_JMPS; s++) {
        if(g_da_ctx.slots[s].active && ti_now >= g_da_ctx.slots[s].ti_end) {any_due = true; break;}
    }
    if(!any_due) {return;}

    const auto t0_clk = std::chrono::steady_clock::now();
    long long cur_dec = 0, cur_rr = 0;
    ghost_exchange_topology_stamp(&cur_dec, &cur_rr);
    const uint64_t topo_ep = ml_engine_pack_topology_epoch(cur_dec, cur_rr);

    /* Publish any completed Engine 1 dist_kin_audit slots collectively before evaluating new windows */
    (void)ml_engine_dag_poll();
    int any_st_l = ml_engine_has_staged_publish() ? 1 : 0, any_st_a = 0;
    MPI_Allreduce(&any_st_l, &any_st_a, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(any_st_a) {(void)ml_engine_collective_publish(MPI_COMM_WORLD, topo_ep);}

    const bool use_gpu = da_use_gpu_path();
    const int n_act = (int)ActiveParticleList.size();
    std::vector<std::pair<MlParticleKey, int>> act_key_map;
    bool act_map_built = false;
    auto kless = [](const std::pair<MlParticleKey, int> &a, const std::pair<MlParticleKey, int> &b) {
        if(a.first.id != b.first.id) {return a.first.id < b.first.id;}
        if(a.first.id_child != b.first.id_child) {return a.first.id_child < b.first.id_child;}
        return a.first.id_gen < b.first.id_gen;
    };

    for(int s = 0; s < ML_DA_NUM_JMPS; s++) {
        DaJmpSlot &sl = g_da_ctx.slots[s];
        if(!sl.active || ti_now < sl.ti_end) {continue;}
        sl.active = false;
        const bool exact_end = (ti_now == sl.ti_end);
        const bool topo_changed = (cur_dec != sl.open_decomps || cur_rr != sl.open_rearrs);
        if(exact_end && topo_changed && !act_map_built && n_act > 0 && n_act <= 262144) {
            if(use_gpu) {
                GIZMO_GPU_ENSURE_ALL_FRESH();
                const Kokkos::DefaultExecutionSpace ex{};
                int *d_act = (int *)gizmo_gpu_alloc_device((size_t)n_act * sizeof(int), "ml_da_ca");
                DaGpuKeyIdx *d_ki = (DaGpuKeyIdx *)gizmo_gpu_alloc_device((size_t)n_act * sizeof(DaGpuKeyIdx), "ml_da_ck");
                if(d_act && d_ki) {
                    Kokkos::deep_copy(ex,
                        Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_act, (size_t)n_act),
                        Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(ActiveParticleList.data(), (size_t)n_act));
                    const struct particle_data *kp = P;
                    const int n_p = NumPart;
                    Kokkos::parallel_for("ml_da_close_keys_gpu", Kokkos::RangePolicy<>(ex, 0, n_act),
                        KOKKOS_LAMBDA(const int k) {
                            const int i = d_act[k];
                            DaGpuKeyIdx r{};
                            if(i >= 0 && i < n_p && ((double)kp[i].Mass > 0.0)) {
                                r.id = (uint64_t)kp[i].ID; r.id_child = (uint64_t)kp[i].ID_child_number;
                                r.id_gen = (uint64_t)kp[i].ID_generation; r.idx = i;
                            } else {
                                r.idx = -1;
                            }
                            d_ki[k] = r;
                        });
                    std::vector<DaGpuKeyIdx> h_ki((size_t)n_act);
                    Kokkos::deep_copy(ex,
                        Kokkos::View<DaGpuKeyIdx*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_ki.data(), (size_t)n_act),
                        Kokkos::View<const DaGpuKeyIdx*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_ki, (size_t)n_act));
                    ex.fence("ml_da_ck_d2h");
                    act_key_map.reserve((size_t)n_act);
                    for(const auto &r : h_ki) {
                        if(r.idx >= 0) {act_key_map.push_back({MlParticleKey{r.id, r.id_child, r.id_gen}, r.idx});}
                    }
                    std::sort(act_key_map.begin(), act_key_map.end(), kless);
                    act_map_built = true;
                }
                if(d_act) {gizmo_gpu_free_device(d_act);}
                if(d_ki)  {gizmo_gpu_free_device(d_ki);}
            } else {
                act_key_map.reserve((size_t)n_act);
                for(int k = 0; k < n_act; k++) {
                    const int i = ActiveParticleList[(size_t)k];
                    if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
                    act_key_map.push_back({MlParticleKey{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number, (uint64_t)P[i].ID_generation}, i});
                }
                std::sort(act_key_map.begin(), act_key_map.end(), kless);
                act_map_built = true;
            }
        }

        /* Acquire published Engine 1 lease BEFORE adding this window's pairs (strict WINDOW-LEVEL holdout!) */
        std::vector<double> cpar;
        bool has_ml = false;
        if(g_da_ctx.op_kin_id >= 0) {
            MlModelLease lease{};
            if(ml_engine_acquire_lease(g_da_ctx.op_kin_id, s, 0ULL, lease, /*host_sync_only=*/true)) {
                cpar.assign(lease.arch.n_params, 0.0);
                has_ml = ml_engine_copy_leased_params_host(lease, cpar.data(), lease.arch.n_params);
                (void)ml_engine_release_lease_raw(lease, nullptr);
            }
        }

        const int nsamp = (int)sl.samples.size();
        long long loc_samp = (long long)nsamp, loc_surv = 0;
        int loc_close_ev = 0;
        if(exact_end && nsamp > 0) {
            std::vector<int> q_idx((size_t)nsamp, -1);
            for(int q = 0; q < nsamp; q++) {
                const DaSampleOpen &rec = sl.samples[(size_t)q];
                if(!topo_changed) {
                    q_idx[(size_t)q] = rec.slot_hint;
                } else if(act_map_built) {
                    std::pair<MlParticleKey, int> target{rec.key, -1};
                    auto it = std::lower_bound(act_key_map.begin(), act_key_map.end(), target, kless);
                    if(it != act_key_map.end() && it->first == rec.key) {
                        auto it2 = it + 1;
                        if(it2 == act_key_map.end() || !(it2->first == rec.key)) {q_idx[(size_t)q] = it->second;}
                    }
                }
            }
            std::vector<DaGpuClosePod> cpods((size_t)nsamp);
            if(use_gpu) {
                GIZMO_GPU_ENSURE_ALL_FRESH();
                const Kokkos::DefaultExecutionSpace ex{};
                int *d_qi = (int *)gizmo_gpu_alloc_device((size_t)nsamp * sizeof(int), "ml_da_qi");
                DaGpuClosePod *d_cp = (DaGpuClosePod *)gizmo_gpu_alloc_device((size_t)nsamp * sizeof(DaGpuClosePod), "ml_da_cp");
                if(d_qi && d_cp) {
                    Kokkos::deep_copy(ex,
                        Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_qi, (size_t)nsamp),
                        Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(q_idx.data(), (size_t)nsamp));
                    const struct particle_data *kp = P;
                    const struct gas_cell_data *kc = CellP;
                    const int n_p = NumPart, n_g = N_gas;
                    Kokkos::parallel_for("ml_da_close_pack_gpu", Kokkos::RangePolicy<>(ex, 0, nsamp),
                        KOKKOS_LAMBDA(const int q) {
                            const int i = d_qi[q];
                            DaGpuClosePod o{};
                            if(i >= 0 && i < n_p && ((double)kp[i].Mass > 0.0)) {
                                o.id = (uint64_t)kp[i].ID; o.id_child = (uint64_t)kp[i].ID_child_number;
                                o.id_gen = (uint64_t)kp[i].ID_generation;
                                o.ptype = (int)kp[i].Type; o.valid = 1;
                                o.has_ev = da_particle_has_discrete_event_dev(i, n_p, n_g, kp, kc);
                                for(int d = 0; d < 3; d++) {
                                    o.x1[d] = (double)kp[i].Pos[d];
                                    o.v1[d] = (double)kp[i].Vel[d];
                                }
                                o.u1 = (kp[i].Type == 0 && i < n_g) ? (double)kc[i].InternalEnergy : 0.0;
                            }
                            d_cp[q] = o;
                        });
                    Kokkos::deep_copy(ex,
                        Kokkos::View<DaGpuClosePod*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(cpods.data(), (size_t)nsamp),
                        Kokkos::View<const DaGpuClosePod*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cp, (size_t)nsamp));
                    ex.fence("ml_da_cp_d2h");
                }
                if(d_qi) {gizmo_gpu_free_device(d_qi);}
                if(d_cp) {gizmo_gpu_free_device(d_cp);}
            } else {
                for(int q = 0; q < nsamp; q++) {
                    const int i = q_idx[(size_t)q];
                    DaGpuClosePod &o = cpods[(size_t)q];
                    if(i >= 0 && i < NumPart && P[i].Mass > 0.0) {
                        o.id = (uint64_t)P[i].ID; o.id_child = (uint64_t)P[i].ID_child_number;
                        o.id_gen = (uint64_t)P[i].ID_generation;
                        o.ptype = (int)P[i].Type; o.valid = 1;
                        o.has_ev = da_particle_has_discrete_event_dev(i, NumPart, N_gas, P, CellP);
                        for(int d = 0; d < 3; d++) {o.x1[d] = (double)P[i].Pos[d]; o.v1[d] = (double)P[i].Vel[d];}
                        o.u1 = (P[i].Type == 0 && i < N_gas) ? (double)CellP[i].InternalEnergy : 0.0;
                    }
                }
            }

            for(int q = 0; q < nsamp; q++) {
                const DaSampleOpen &rec = sl.samples[(size_t)q];
                const DaGpuClosePod &cp = cpods[(size_t)q];
                if(!cp.valid || cp.id != rec.key.id || cp.id_child != rec.key.id_child ||
                   cp.id_gen != rec.key.id_gen || cp.ptype != rec.ptype) {continue;}
                loc_surv++;
                if(cp.has_ev) {loc_close_ev = 1;}

                double xb[3], vb[3];
                for(int d = 0; d < 3; d++) {
                    xb[d] = rec.x0[d] + rec.v0[d] * sl.df_w;
                    vb[d] = rec.v0[d] + 0.5 * rec.a0[d] * sl.gk_w;
                }
                double rx = cp.x1[0] - xb[0], ry = cp.x1[1] - xb[1], rz = cp.x1[2] - xb[2];
                da_wrap_delta(rx, ry, rz);
                const double rvx = cp.v1[0] - vb[0], rvy = cp.v1[1] - vb[1], rvz = cp.v1[2] - vb[2];

                const double ex_b = sqrt(rx*rx + ry*ry + rz*rz) / rec.h_len;
                const double ev_b = sqrt(rvx*rvx + rvy*rvy + rvz*rvz) / sl.v_scale;
                if(std::isfinite(ex_b) && sl.err_x_base.size() < 65536u) {sl.err_x_base.push_back(ex_b);}
                if(std::isfinite(ev_b) && sl.err_v_base.size() < 65536u) {sl.err_v_base.push_back(ev_b);}
                if(rec.ptype == 0 && rec.u0 > 0.0 && cp.u1 > 0.0) {
                    const double eu = fabs(log(cp.u1 / rec.u0));
                    if(std::isfinite(eu) && sl.err_u_base.size() < 65536u) {sl.err_u_base.push_back(eu);}
                }

                const double tgt[6] = {
                    (rx*rec.e1[0] + ry*rec.e1[1] + rz*rec.e1[2]) / rec.h_len,
                    (rx*rec.e2[0] + ry*rec.e2[1] + rz*rec.e2[2]) / rec.h_len,
                    (rx*rec.e3[0] + ry*rec.e3[1] + rz*rec.e3[2]) / rec.h_len,
                    (rvx*rec.e1[0] + rvy*rec.e1[1] + rvz*rec.e1[2]) / sl.v_scale,
                    (rvx*rec.e2[0] + rvy*rec.e2[1] + rvz*rec.e2[2]) / sl.v_scale,
                    (rvx*rec.e3[0] + rvy*rec.e3[1] + rvz*rec.e3[2]) / sl.v_scale
                };
                constexpr double DA_TGT_SCALE = 0.05;
                if(has_ml) {
                    double pred[ML_DA_KIN_OUT] = {0.0};
                    da_eval_mlp_host(cpar.data(), rec.feat, pred);
                    const double dx0 = tgt[0] - pred[0] * DA_TGT_SCALE, dx1 = tgt[1] - pred[1] * DA_TGT_SCALE, dx2 = tgt[2] - pred[2] * DA_TGT_SCALE;
                    const double dv0 = tgt[3] - pred[3] * DA_TGT_SCALE, dv1 = tgt[4] - pred[4] * DA_TGT_SCALE, dv2 = tgt[5] - pred[5] * DA_TGT_SCALE;
                    const double ex_m = sqrt(dx0*dx0 + dx1*dx1 + dx2*dx2);
                    const double ev_m = sqrt(dv0*dv0 + dv1*dv1 + dv2*dv2);
                    if(std::isfinite(ex_m) && sl.err_x_ml.size() < 65536u) {sl.err_x_ml.push_back(ex_m);}
                    if(std::isfinite(ev_m) && sl.err_v_ml.size() < 65536u) {sl.err_v_ml.push_back(ev_m);}
                }

                bool fin_ok = true;
                for(int d = 0; d < 6; d++) {if(!std::isfinite(tgt[d]) || fabs(tgt[d]) > 10.0) {fin_ok = false; break;}}
                if(fin_ok && sl.train_n_rows < 512) {
                    for(int d = 0; d < ML_DA_KIN_IN; d++) {sl.train_rows.push_back(rec.feat[d]);}
                    for(int d = 0; d < ML_DA_KIN_OUT; d++) {sl.train_rows.push_back(tgt[d] / DA_TGT_SCALE);}
                    sl.train_rows.push_back(1.0);
                    sl.train_n_rows++;
                }
            }
        }

        long long glob_s[2] = {0, 0}, loc_s[2] = {loc_samp, loc_surv};
        int glob_close_ev = 0, loc_dec_chg = (cur_dec != sl.open_decomps) ? 1 : 0, glob_dec_chg = 0;
        int glob_tr_rows = 0;
        MPI_Allreduce(loc_s, &glob_s, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_close_ev, &glob_close_ev, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_dec_chg,  &glob_dec_chg,  1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        MPI_Allreduce(&sl.train_n_rows, &glob_tr_rows, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

        sl.n_wins++;
        if(sl.open_tier_a_clean && glob_close_ev == 0 && glob_s[1] == glob_s[0] && glob_dec_chg == 0) {
            sl.n_tier_a_clean++;
        }
        if(glob_dec_chg != 0) {sl.n_decomp_inside++;}
        sl.n_sampled_tot  += glob_s[0];
        sl.n_survived_tot += glob_s[1];
        if(has_ml) {sl.n_ml_eval_wins++;}
        sl.samples.clear();

        /* Collective Rank-0 Engine 1 idle-GPU submission (uniform owner_rank=0, zero rank drift!) */
        if(g_da_ctx.op_kin_id >= 0 && glob_tr_rows >= 256 && sl.n_train_sub < 3) {
            int n_ranks = 1;
            MPI_Comm_size(MPI_COMM_WORLD, &n_ranks);
            const int loc_d = (int)sl.train_rows.size();
            std::vector<int> rcnt, rdisp;
            if(ThisTask == 0) {rcnt.assign((size_t)n_ranks, 0); rdisp.assign((size_t)n_ranks, 0);}
            MPI_Gather(&loc_d, 1, MPI_INT, ThisTask == 0 ? rcnt.data() : nullptr, 1, MPI_INT, 0, MPI_COMM_WORLD);
            int tot_d = 0;
            if(ThisTask == 0) {
                for(int rk = 0; rk < n_ranks; rk++) {rdisp[(size_t)rk] = tot_d; tot_d += rcnt[(size_t)rk];}
            }
            std::vector<double> all_tr;
            if(ThisTask == 0) {all_tr.resize((size_t)std::max(1, tot_d), 0.0);}
            MPI_Gatherv(sl.train_rows.empty() ? nullptr : sl.train_rows.data(), loc_d, MPI_DOUBLE,
                        ThisTask == 0 ? all_tr.data() : nullptr,
                        ThisTask == 0 ? rcnt.data() : nullptr,
                        ThisTask == 0 ? rdisp.data() : nullptr, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            int sub_ok = 0;
            if(ThisTask == 0) {
                const int n_all = std::min(1024, tot_d / ML_DA_KIN_STRIDE);
                if(n_all >= 256) {
                    std::vector<uint64_t> skeys((size_t)n_all);
                    for(int q = 0; q < n_all; q++) {skeys[(size_t)q] = (uint64_t)q + 1ULL;}
                    if(ml_engine_stage_samples_host(g_da_ctx.op_kin_id, s, all_tr.data(),
                                                    skeys.data(), nullptr, n_all, false)) {
                        MlDagRequest req{};
                        req.topology_epoch = topo_ep;
                        req.split_seed     = 0x3b0000ULL + (uint64_t)(s * 100 + sl.n_train_sub);
                        req.total_steps    = 128;
                        req.quantum_steps  = 16;
                        req.priority       = 0.15;
                        req.warm_start     = (sl.n_train_sub > 0) ? 1 : 0;
                        req.local_only     = 0;
                        req.meta.valid     = 1;
                        for(int d = 0; d < ML_DA_KIN_IN; d++) {req.meta.in_min[d] = -2.0; req.meta.in_max[d] = 2.0;}
                        if(ml_engine_dag_submit(g_da_ctx.op_kin_id, s, req) != 0ULL) {sub_ok = 1;}
                    }
                }
            }
            MPI_Bcast(&sub_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
            if(sub_ok) {
                sl.n_train_sub++;
                sl.train_rows.clear();
                sl.train_n_rows = 0;
            }
        }
    }

    g_da_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
}

static inline void ml_dist_audit_finalize_and_report(void)
{
    if(!g_da_ctx.inited) {return;}
    double max_oh_ms = 0.0;
    MPI_Reduce(&g_da_ctx.overhead_ms_tot, &max_oh_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    bool any_wins = false;
    for(int s = 0; s < ML_DA_NUM_JMPS; s++) {
        if(g_da_ctx.slots[s].n_wins > 0) {any_wins = true; break;}
    }
    if(!any_wins) {return;}
    if(ThisTask == 0) {
        printf("ML_DIST_FLOW_AUDIT summary (Stage 3B-v0 passive KETJU-contract GPU, maxrank_oh=%.2f ms):\n", max_oh_ms);
        for(int s = 0; s < ML_DA_NUM_JMPS; s++) {
            DaJmpSlot &sl = g_da_ctx.slots[s];
            if(sl.n_wins <= 0) {continue;}
            const double ta_f   = 100.0 * (double)sl.n_tier_a_clean / (double)sl.n_wins;
            const double surv_f = (sl.n_sampled_tot > 0) ? (100.0 * (double)sl.n_survived_tot / (double)sl.n_sampled_tot) : 0.0;
            const double dec_f  = 100.0 * (double)sl.n_decomp_inside / (double)sl.n_wins;
            printf("  jmp=%d wins=%lld tierA_clean=%.1f%% surv=%.1f%% decomp=%.1f%% max_om=%lld max_rk=%lld "
                   "base_dx(p50/p95/p99=%.3e/%.3e/%.3e) base_dv(p50/p95/p99=%.3e/%.3e/%.3e) base_du(p50/p95=%.3e/%.3e) "
                   "ml_wins=%lld ml_dx(p50/p95/p99=%.3e/%.3e/%.3e) ml_dv(p50/p95/p99=%.3e/%.3e/%.3e)\n",
                   sl.jmp, sl.n_wins, ta_f, surv_f, dec_f, sl.max_omega_seen, sl.max_rank_seen,
                   da_quantile(sl.err_x_base, 0.50), da_quantile(sl.err_x_base, 0.95), da_quantile(sl.err_x_base, 0.99),
                   da_quantile(sl.err_v_base, 0.50), da_quantile(sl.err_v_base, 0.95), da_quantile(sl.err_v_base, 0.99),
                   da_quantile(sl.err_u_base, 0.50), da_quantile(sl.err_u_base, 0.95),
                   sl.n_ml_eval_wins,
                   da_quantile(sl.err_x_ml, 0.50), da_quantile(sl.err_x_ml, 0.95), da_quantile(sl.err_x_ml, 0.99),
                   da_quantile(sl.err_v_ml, 0.50), da_quantile(sl.err_v_ml, 0.95), da_quantile(sl.err_v_ml, 0.99));
        }
        fflush(stdout);
    }
}
#else
static inline void ml_dist_audit_after_opening_kick(int, bool) {}
static inline void ml_dist_audit_before_closing_kick(int, bool) {}
static inline void ml_dist_audit_finalize_and_report(void) {}
#endif

} // namespace ml_dist_audit

#endif /* GIZMO_ML_DIST_FLOW_AUDIT_H */
