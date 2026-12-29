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
 *   - Zero NumPart scans: inspects ActiveParticleList only (O(N_active) at aligned t_0)
 *   - Comoving drift/gravkick factors (get_drift_factor_undilated / get_gravkick_factor)
 *   - Strict window-level holdout (never particle-level leakage inside one window)
 *   - Reports per jmp in {1, 2, 3, 4}:
 *       n_wins, tier_a_clean_frac, survival_frac, decomp_frac, max_rank_omega,
 *       exact baseline (med/p95/p99) vs Engine-1 neural residual (med/p95/p99)
 *       for position (|dx|/h), velocity (|dv|/v_char), and gas thermal (|dlog u|).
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
#include "ml_engine.h"
#include "ml_deploy_engine.h"

namespace ml_dist_audit {

constexpr int ML_DA_NUM_JMPS      = 4;     /* jmp = 1, 2, 3, 4 (2x, 4x, 8x, 16x step collapse) */
constexpr int ML_DA_SAMPLE_CAP    = 1024;  /* max sampled members per rank per window */
constexpr int ML_DA_COOLDOWN_STEP = 16;    /* min sync points between passive captures per jmp */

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

struct DaJmpSlot {
    bool      active         = false;
    int       jmp            = 1;
    int       b_cut          = 0;
    int64_t   ti_beg         = 0;
    int64_t   ti_end         = 0;
    long long open_decomps   = 0;
    long long open_rearrs    = 0;
    int       open_step      = -100000;
    int       open_tier_a_clean = 1;
    double    df_w           = 0.0; /* comoving drift factor (t_0 -> t_1) */
    double    gk_w           = 0.0; /* comoving gravkick factor (t_0 -> t_1) */
    double    dt_phys        = 0.0; /* physical dt over [t_0, t_1] */
    double    v_scale        = 1.0;
    double    r_scale        = 1.0;
    long long glob_omega     = 0;
    long long max_rank_omega = 0;
    std::vector<DaSampleOpen> samples;

    /* Aggregate stats across all completed windows for this jmp */
    long long n_wins          = 0;
    long long n_tier_a_clean  = 0;
    long long n_decomp_inside = 0;
    long long n_sampled_tot   = 0;
    long long n_survived_tot  = 0;
    long long max_omega_seen  = 0;
    long long max_rank_seen   = 0;
    std::vector<double> err_x_base;
    std::vector<double> err_v_base;
    std::vector<double> err_u_base;
    std::vector<double> err_x_ml;
    std::vector<double> err_v_ml;
    long long n_ml_eval_wins  = 0;
    long long n_train_sub     = 0;

    /* Rolling window-level training reservoir (flushed to Engine 1 idle GPU) */
    std::vector<double> train_rows; /* flat rows of ML_DA_KIN_STRIDE doubles */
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
    /* Orthogonalize a against e1; fall back to least-aligned coordinate axis if collinear */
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
    sp.arch.head_kind = ML_HEAD_DIRECT;
    sp.arch.phys_xform = ML_XFORM_IDENTITY;
    sp.arch.layers[0] = {ML_LAYER_DENSE, ML_DA_KIN_IN, ML_DA_KIN_H,  ML_ACT_TANH,   0u, 0u, 0u, 0u};
    sp.arch.layers[1] = {ML_LAYER_DENSE, ML_DA_KIN_H,  ML_DA_KIN_H,  ML_ACT_TANH,   0u, 0u, 0u, 0u};
    sp.arch.layers[2] = {ML_LAYER_DENSE, ML_DA_KIN_H,  ML_DA_KIN_OUT, ML_ACT_LINEAR, 0u, 0u, 0u, 0u};
    sp.loss.loss_kind = ML_LOSS_HUBER;
    sp.loss.huber_delta = 0.25;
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
        for(int s = 0; s < ML_DA_NUM_JMPS; s++) {
            (void)ml_engine_set_slot_owner(g_da_ctx.op_kin_id, s, ThisTask);
        }
    }
}

#ifndef GIZMO_ML_STANDALONE_TEST
static inline bool da_particle_has_discrete_event(int i)
{
    if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {return false;}
    if(P[i].wakeup != 0) {return true;}
    if(P[i].Type == 0 && i < N_gas) {
#ifdef GALSF
        if((double)CellP[i].Sfr > 0.0) {return true;}
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_HIIHEATING)
        if((double)CellP[i].DelayTimeHII > 0.0) {return true;}
#endif
#ifdef SINK_THERMALFEEDBACK
        if((double)CellP[i].Injected_Sink_Energy != 0.0) {return true;}
#endif
    }
#ifdef SINK_PARTICLES
    if(P[i].Type == 5) {
        if(P[i].SwallowID != 0) {return true;}
    }
#endif
    return false;
}

static inline void da_wrap_delta(double &dx, double &dy, double &dz)
{
#ifdef BOX_PERIODIC
    NEAREST_XYZ(dx, dy, dz, -1);
#else
    (void)dx; (void)dy; (void)dz;
#endif
}

/* Exact KETJU opening phase: called right after do_first_halfstep_kick(). */
static inline void ml_dist_audit_after_opening_kick(int ss_mode, bool primary_window_active)
{
    if(ss_mode <= 0 || primary_window_active || All.NumCurrentTiStep <= 0) {return;}
    const auto t0_clk = std::chrono::steady_clock::now();
    da_init_if_needed();

    /* Inspect global timebin occupancy in O(TIMEBINS) (already synchronized!) */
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

    /* Only run when there is at least one free slot aligned with ti_now and past cooldown. */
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

    /* For each due jmp slot, capture stratified sample from ActiveParticleList (O(N_active), ZERO NumPart scan!) */
    long long cur_dec = 0, cur_rr = 0;
    ghost_exchange_topology_stamp(&cur_dec, &cur_rr);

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

        /* Count local Omega members, Tier-A cleanliness, and moments over ActiveParticleList only */
        long long loc_om = 0;
        int loc_ev = 0;
        double loc_mom[3] = {0.0, 0.0, 0.0}; /* [sum v^2, sum h, count] */
        for(int k = 0; k < n_act; k++) {
            const int i = ActiveParticleList[(size_t)k];
            if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
            if((int)P[i].TimeBin >= bc) {continue;}
            loc_om++;
            if(da_particle_has_discrete_event(i)) {loc_ev = 1;}
            const double v2 = (double)P[i].Vel[0]*P[i].Vel[0] + (double)P[i].Vel[1]*P[i].Vel[1] + (double)P[i].Vel[2]*P[i].Vel[2];
            const double hi = std::max(1.0e-12, (double)ForceSoftening_KernelRadius(i));
            loc_mom[0] += v2;
            loc_mom[1] += hi;
            loc_mom[2] += 1.0;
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
        const int stride = std::max(1, (int)((loc_om + ML_DA_SAMPLE_CAP - 1) / ML_DA_SAMPLE_CAP));
        long long seen = 0;
        for(int k = 0; k < n_act && (int)sl.samples.size() < ML_DA_SAMPLE_CAP; k++) {
            const int i = ActiveParticleList[(size_t)k];
            if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
            if((int)P[i].TimeBin >= bc) {continue;}
            if((seen++ % stride) != 0) {continue;}

            DaSampleOpen rec{};
            rec.key.id       = (uint64_t)P[i].ID;
            rec.key.id_child = (uint64_t)P[i].ID_child_number;
            rec.key.id_gen   = (uint64_t)P[i].ID_generation;
            rec.slot_hint    = i;
            rec.ptype        = (int)P[i].Type;
            for(int d = 0; d < 3; d++) {
                rec.x0[d] = (double)P[i].Pos[d];
                rec.v0[d] = (double)P[i].Vel[d];
                double acc = (double)P[i].GravAccel[d];
#ifdef PMGRID
                acc += (double)P[i].GravPM[d];
#endif
                if(P[i].Type == 0 && i < N_gas) {acc += (double)CellP[i].HydroAccel[d];}
                rec.a0[d] = acc;
            }
            rec.h_len  = std::max(1.0e-12, (P[i].Type == 0 && (double)P[i].KernelRadius > 0.0)
                                  ? (double)P[i].KernelRadius : (double)ForceSoftening_KernelRadius(i));
            rec.dt_loc = std::max(1.0e-30, (double)get_particle_timestep_in_physical(i, P));
            if(P[i].Type == 0 && i < N_gas) {
                rec.cs0   = (double)CellP[i].effective_soundspeed();
                rec.divv0 = (double)P[i].Particle_DivVel;
                rec.u0    = std::max(1.0e-30, (double)CellP[i].InternalEnergy);
#ifdef COOLING
                rec.ne0   = (double)CellP[i].Ne;
#endif
            }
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
            rec.feat[6] = (P[i].Type == 0) ? 1.0 : -1.0;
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
        /* A primary super-step window fired; cancel any overlapping passive audit slot so native accuracy is uncontaminated. */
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

    /* Build fast key->slot map over ActiveParticleList ONLY when topology changed (O(N_active)!) */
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
        if(topo_changed && !act_map_built) {
            act_key_map.reserve((size_t)n_act);
            for(int k = 0; k < n_act; k++) {
                const int i = ActiveParticleList[(size_t)k];
                if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
                MlParticleKey kk{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number, (uint64_t)P[i].ID_generation};
                act_key_map.push_back({kk, i});
            }
            std::sort(act_key_map.begin(), act_key_map.end(), kless);
            act_map_built = true;
        }

        /* Acquire current published Engine 1 lease BEFORE adding this window's pairs (strict WINDOW-LEVEL holdout!) */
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

        long long loc_samp = (long long)sl.samples.size(), loc_surv = 0;
        int loc_close_ev = 0;
        if(exact_end) {
            for(const DaSampleOpen &rec : sl.samples) {
                int i = -1;
                if(!topo_changed && rec.slot_hint >= 0 && rec.slot_hint < NumPart &&
                   (uint64_t)P[rec.slot_hint].ID == rec.key.id &&
                   (uint64_t)P[rec.slot_hint].ID_child_number == rec.key.id_child &&
                   (uint64_t)P[rec.slot_hint].ID_generation == rec.key.id_gen) {
                    i = rec.slot_hint;
                } else if(act_map_built) {
                    std::pair<MlParticleKey, int> target{rec.key, -1};
                    auto it = std::lower_bound(act_key_map.begin(), act_key_map.end(), target, kless);
                    if(it != act_key_map.end() && it->first == rec.key) {
                        /* Drop ambiguous duplicate keys cleanly (Claude P1-8) */
                        auto it2 = it + 1;
                        if(it2 == act_key_map.end() || !(it2->first == rec.key)) {i = it->second;}
                    }
                }
                if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0) || (int)P[i].Type != rec.ptype) {continue;}
                loc_surv++;
                if(da_particle_has_discrete_event(i)) {loc_close_ev = 1;}

                /* 2nd-order comoving Lagrangian baseline (post-opening-kick v0 -> pre-closing-kick v1) */
                double xb[3], vb[3];
                for(int d = 0; d < 3; d++) {
                    xb[d] = rec.x0[d] + rec.v0[d] * sl.df_w;
                    vb[d] = rec.v0[d] + 0.5 * rec.a0[d] * sl.gk_w;
                }
                double rx = (double)P[i].Pos[0] - xb[0];
                double ry = (double)P[i].Pos[1] - xb[1];
                double rz = (double)P[i].Pos[2] - xb[2];
                da_wrap_delta(rx, ry, rz);
                const double rvx = (double)P[i].Vel[0] - vb[0];
                const double rvy = (double)P[i].Vel[1] - vb[1];
                const double rvz = (double)P[i].Vel[2] - vb[2];

                const double ex_b = sqrt(rx*rx + ry*ry + rz*rz) / rec.h_len;
                const double ev_b = sqrt(rvx*rvx + rvy*rvy + rvz*rvz) / sl.v_scale;
                if(std::isfinite(ex_b) && sl.err_x_base.size() < 65536u) {sl.err_x_base.push_back(ex_b);}
                if(std::isfinite(ev_b) && sl.err_v_base.size() < 65536u) {sl.err_v_base.push_back(ev_b);}
                if(rec.ptype == 0 && i < N_gas && rec.u0 > 0.0 && (double)CellP[i].InternalEnergy > 0.0) {
                    const double eu = fabs(log((double)CellP[i].InternalEnergy / rec.u0));
                    if(std::isfinite(eu) && sl.err_u_base.size() < 65536u) {sl.err_u_base.push_back(eu);}
                }

                /* Express residual in particle's SO(3) local orthonormal frame [e1, e2, e3] */
                const double tgt[6] = {
                    (rx*rec.e1[0] + ry*rec.e1[1] + rz*rec.e1[2]) / rec.h_len,
                    (rx*rec.e2[0] + ry*rec.e2[1] + rz*rec.e2[2]) / rec.h_len,
                    (rx*rec.e3[0] + ry*rec.e3[1] + rz*rec.e3[2]) / rec.h_len,
                    (rvx*rec.e1[0] + rvy*rec.e1[1] + rvz*rec.e1[2]) / sl.v_scale,
                    (rvx*rec.e2[0] + rvy*rec.e2[1] + rvz*rec.e2[2]) / sl.v_scale,
                    (rvx*rec.e3[0] + rvy*rec.e3[1] + rvz*rec.e3[2]) / sl.v_scale
                };
                if(has_ml) {
                    double pred[ML_DA_KIN_OUT] = {0.0};
                    da_eval_mlp_host(cpar.data(), rec.feat, pred);
                    const double dx0 = tgt[0] - pred[0], dx1 = tgt[1] - pred[1], dx2 = tgt[2] - pred[2];
                    const double dv0 = tgt[3] - pred[3], dv1 = tgt[4] - pred[4], dv2 = tgt[5] - pred[5];
                    const double ex_m = sqrt(dx0*dx0 + dx1*dx1 + dx2*dx2);
                    const double ev_m = sqrt(dv0*dv0 + dv1*dv1 + dv2*dv2);
                    if(std::isfinite(ex_m) && sl.err_x_ml.size() < 65536u) {sl.err_x_ml.push_back(ex_m);}
                    if(std::isfinite(ev_m) && sl.err_v_ml.size() < 65536u) {sl.err_v_ml.push_back(ev_m);}
                }

                /* Append exact multi-step transition to window-level training reservoir */
                bool fin_ok = true;
                for(int d = 0; d < 6; d++) {if(!std::isfinite(tgt[d]) || fabs(tgt[d]) > 10.0) {fin_ok = false; break;}}
                if(fin_ok && sl.train_n_rows < 2048) {
                    for(int d = 0; d < ML_DA_KIN_IN; d++) {sl.train_rows.push_back(rec.feat[d]);}
                    for(int d = 0; d < ML_DA_KIN_OUT; d++) {sl.train_rows.push_back(tgt[d]);}
                    sl.train_rows.push_back(1.0); /* sample weight */
                    sl.train_n_rows++;
                }
            }
        }

        long long glob_s[2] = {0, 0}, loc_s[2] = {loc_samp, loc_surv};
        int glob_close_ev = 0, loc_dec_chg = (cur_dec != sl.open_decomps) ? 1 : 0, glob_dec_chg = 0;
        MPI_Allreduce(loc_s, &glob_s, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_close_ev, &glob_close_ev, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_dec_chg,  &glob_dec_chg,  1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);

        sl.n_wins++;
        if(sl.open_tier_a_clean && glob_close_ev == 0 && glob_s[1] == glob_s[0] && glob_dec_chg == 0) {
            sl.n_tier_a_clean++;
        }
        if(glob_dec_chg != 0) {sl.n_decomp_inside++;}
        sl.n_sampled_tot  += glob_s[0];
        sl.n_survived_tot += glob_s[1];
        if(has_ml) {sl.n_ml_eval_wins++;}
        sl.samples.clear();

        /* Submit idle-GPU Engine 1 training job once >= 256 samples accumulated across >= 1 window */
        if(g_da_ctx.op_kin_id >= 0 && sl.train_n_rows >= 256 && sl.n_train_sub < 4) {
            std::vector<uint64_t> skeys((size_t)sl.train_n_rows);
            for(int q = 0; q < sl.train_n_rows; q++) {skeys[(size_t)q] = (uint64_t)q + 1ULL;}
            if(ml_engine_stage_samples_host(g_da_ctx.op_kin_id, s, sl.train_rows.data(),
                                            skeys.data(), nullptr, sl.train_n_rows, false)) {
                MlDagRequest req{};
                req.topology_epoch = ml_engine_pack_topology_epoch(cur_dec, cur_rr);
                req.split_seed     = 0x3b0000ULL + (uint64_t)(s * 100 + sl.n_train_sub);
                req.total_steps    = 128;
                req.quantum_steps  = 16;
                req.priority       = 0.20;
                req.warm_start     = (sl.n_train_sub > 0) ? 1 : 0;
                req.local_only     = 1;
                req.meta.valid     = 1;
                for(int d = 0; d < ML_DA_KIN_IN; d++) {req.meta.in_min[d] = -2.0; req.meta.in_max[d] = 2.0;}
                if(ml_engine_dag_submit(g_da_ctx.op_kin_id, s, req) != 0ULL) {
                    sl.n_train_sub++;
                    sl.train_rows.clear();
                    sl.train_n_rows = 0;
                }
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
        printf("ML_DIST_FLOW_AUDIT summary (Stage 3B-v0 passive KETJU-contract, maxrank_oh=%.2f ms):\n", max_oh_ms);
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
