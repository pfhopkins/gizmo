/* ============================================================================
 * GIZMO-ML Stage 3B-v1: Live KETJU-Contract Distributed Multi-Region Flow-Map
 * Super-Stepper (`src/ml/ml_dist_flow_live.h`, included by `src/ml/ml_superstep.cc`)
 *
 * Implements Stage 3B Rev 2 (`OPEN_gizmo_ml_stage3b_distributed_design.md`)
 * following unanimous Claude + Codex 0th-order critiques:
 *   - ZERO hardcoded radii, particle-type assumptions, or compile-flag refusals (Law 1)
 *   - 100% GPU-resident HBM3e O(N_active) path (ZERO NumPart scans, ZERO host HMM faults)
 *   - Exact KETJU kick-drift-kick chord contract (ZERO shared-core edits):
 *       1) prepare_and_vote(t_0): Tier-A cleanliness + alignment + global vote AT t_0
 *       2) maybe_promote_bin(t_0): promotes ALL i in Omega(b_cut) to b_cut -> skips 2^jmp - 1 syncs
 *       3) arm_drift_after_opening_kick(t_0): GPU flow-map MLP predicts higher-order KDK residual
 *          (dx_res, dv_res) in SO(3) local frame with exact zero-sum momentum projection, writes
 *          v_chord = v_half + dx_res / df_w (+ P.dp + gizmo_motion_bound_raise)
 *       4) close_due_windows(t_1): restores v_pre_close = v_half + dv_res (+ P.dp + VelPred)
 *          BEFORE native gravity/hydro/closing-kick at t_1 (ZERO TreeReconstructFlag=1 rebuild!)
 *   - Forward native shadow audit every N_audit=10 windows (ZERO Ti_Current rewind!):
 *       strict window-level holdout accuracy gating, dynamic jmp ladder (1..6 = 2x..64x),
 *       automatic OOD step-down + idle-GPU Engine 1 retraining (uniform owner_rank=0).
 * ============================================================================ */

#ifndef GIZMO_ML_DIST_FLOW_LIVE_H
#define GIZMO_ML_DIST_FLOW_LIVE_H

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
#ifndef GIZMO_ML_STANDALONE_TEST
#include "../gravity/gpu_gravity_tree.h"
#endif

namespace ml_dist_live {

constexpr int ML_DL_MAX_JMP       = 8;      /* jmp = 1..8 (2x..256x deep-sync collapse!) */
constexpr int ML_DL_OP_SLOTS      = 6;      /* Engine 1 slots (keeps total <= ML_MAX_SLOTS_TOTAL=104) */
constexpr int ML_DL_SAMPLE_CAP    = 512;    /* max sampled members/rank for shadow audit */
constexpr int ML_DL_AUDIT_CADENCE = 12;     /* forward native shadow audit every 12 live windows */
constexpr int ML_DL_MAX_RANK_MEM  = 262144; /* bounded per-rank HBM3e scratch (~24 MiB) */

/* Stage 3B-v2.3: 18 scale-free Galilean-invariant multi-scale features -> 48 -> 48 -> 6
 * (3,558 params <= 4,096 ML_MAX_ONLINE_PARAMS, 0 extra HBM; uses Engine 1's L2-backed
 * cooperative-warp path at active_lanes=8 -> ~50 us single whole-step launch, 0 split drops!) */
constexpr int ML_DL_KIN_IN        = 18;
constexpr int ML_DL_KIN_H         = 48;
constexpr int ML_DL_KIN_OUT       = 6;
constexpr int ML_DL_KIN_STRIDE    = ML_DL_KIN_IN + ML_DL_KIN_OUT + 1; /* 25 <= 32 */
constexpr double ML_DL_TGT_SCALE  = 0.05;

/* Strict window-level holdout gates (p95 across all sampled particles in Omega(b_cut)) */
constexpr double ML_DL_CERT_P95_X = 0.06;   /* <= 6% of smoothing/softening length */
constexpr double ML_DL_CERT_P95_V = 0.15;   /* <= 15% of characteristic velocity */
constexpr double ML_DL_OOD_P95_X  = 0.10;   /* OOD step-down threshold */
constexpr double ML_DL_OOD_P95_V  = 0.25;

struct DlSampleOpen {
    MlParticleKey key{};
    int           slot_hint = -1;
    int           ptype     = 0;
    double        x0[3]     = {0.0, 0.0, 0.0};
    double        vh_kdk[3] = {0.0, 0.0, 0.0}; /* reconstructed KDK half-kick vel at b_cut */
    double        a0[3]     = {0.0, 0.0, 0.0};
    double        e1[3]     = {1.0, 0.0, 0.0};
    double        e2[3]     = {0.0, 1.0, 0.0};
    double        e3[3]     = {0.0, 0.0, 1.0};
    double        h_len     = 1.0;
    double        dt_loc    = 1.0;
    double        u0        = 0.0;
    double        feat[ML_DL_KIN_IN] = {0.0};
};

struct DlAncCtx {
    int    ok0   = 0;
    int    ok1   = 0;
    double vs0[3] = {0.0, 0.0, 0.0}; /* level-0 parent bulk velocity for Galilean invariance */
    double dr0[3] = {0.0, 0.0, 0.0};
    double m0     = 0.0;
    double l0     = 0.0;
    double dr1[3] = {0.0, 0.0, 0.0};
    double m1     = 0.0;
    double l1     = 0.0;
};

struct DlGpuOpenPod {
    uint64_t id, id_child, id_gen;
    int      slot_hint, ptype, valid, has_ev;
    double   x0[3], v0[3], a0[3];
    double   h_len, dt_loc, cs0, divv0, u0, gk_loc;
    DlAncCtx anc;
};

struct DlGpuClosePod {
    uint64_t id, id_child, id_gen;
    int      ptype, valid, has_ev;
    double   x1[3], v1[3], a1[3], u1;
};

struct DlLiveMemberPod {
    uint64_t id, id_child, id_gen;
    int      idx;
    double   v_pre_close[3];
    double   v_chord[3];
    double   dv_res[3];
    double   mass;
};

struct DlJmpState {
    int       jmp            = 1;
    bool      certified      = false;
    bool      use_ml_res     = false;
    int       audit_wins     = 0;
    int       audit_pass     = 0;
    int       audit_fail     = 0;
    double    last_base_p95x = 1.0;
    double    last_base_p95v = 1.0;
    double    last_ml_p95x   = 1.0;
    double    last_ml_p95v   = 1.0;
    long long live_wins      = 0;
    long long live_promoted  = 0;
    long long train_sub      = 0;
    int       last_had_ml    = 0;
    int       wins_since_audit = 0; /* per-jmp live windows since THIS jmp last audited */
    std::vector<double> train_rows;
    int       train_n_rows   = 0;
};

struct DlShadowSlot {
    bool      active         = false;
    int       jmp            = 1;
    int       b_cut          = 0;
    int64_t   ti_beg         = 0;
    int64_t   ti_end         = 0;
    long long open_decomps   = 0;
    long long open_rearrs    = 0;
    double    df_w           = 0.0;
    double    gk_w           = 0.0;
    double    dt_phys        = 0.0;
    double    v_scale        = 1.0;
    double    r_scale        = 1.0;
    std::vector<DlSampleOpen> samples;
};

struct DlCtx {
    bool      inited             = false;
    int       op_kin_id          = -1;
    int       cur_jmp            = 0; /* highest currently certified jmp (0 = none yet, 1..ML_DL_MAX_JMP) */
    int       tot_wins_since_climb = 0;
    int       probe_cooldown     = 0;

    /* Live super-step window state (at most one active window at a time) */
    bool      win_open           = false;
    bool      win_armed          = false;
    bool      win_used_ml        = false;
    bool      just_closed_win    = false;
    int       win_jmp            = 0;
    int       win_b_cut          = 0;
    int64_t   win_ti_beg         = 0;
    int64_t   win_ti_end         = 0;
    double    win_df_w           = 0.0;
    double    win_gk_w           = 0.0;
    double    win_dt_phys        = 0.0;
    double    win_v_scale        = 1.0;
    double    win_r_scale        = 1.0;
    long long win_glob_omega     = 0;
    std::vector<int>             win_mem_idx;
    std::vector<DlLiveMemberPod> h_mem_pods;      /* CPU fallback pods when !dl_use_gpu() */
    std::vector<uint8_t>         is_member;       /* persistent O(NumPart) zeroed mask, cleared O(n_mem) */
    DlLiveMemberPod             *d_mem_pods       = nullptr;
    size_t                       d_mem_pods_cap   = 0u;
    int                         *d_act_buf        = nullptr;
    int                         *d_nb_buf         = nullptr;
    size_t                       d_act_buf_cap    = 0u;
    double                      *d_mlp_params     = nullptr;
    size_t                       d_mlp_params_cap = 0u;

    DlJmpState   jmps[ML_DL_MAX_JMP];
    DlShadowSlot shadow;

    /* Telemetry */
    double    overhead_ms_tot    = 0.0;
    long long stat_live_wins     = 0;
    long long stat_ml_res_wins   = 0;
    long long stat_live_promoted = 0;
    long long stat_syncs_skipped = 0;
    long long stat_shadow_audits = 0;
    long long stat_ood_stepdowns = 0;
    long long stat_tierb_vetoes  = 0;
    int       stat_max_jmp_live  = 0;
};

static DlCtx g_dl_ctx;

KOKKOS_INLINE_FUNCTION
static void dl_build_orthonormal_frame(const double v[3], const double a[3],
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
    if(u2n <= 1.0e-12 * (an > 1.0 ? an : 1.0)) {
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

KOKKOS_INLINE_FUNCTION
static void dl_eval_mlp(const double *p, const double xin[ML_DL_KIN_IN], double yout[ML_DL_KIN_OUT])
{
    double h0[ML_DL_KIN_H], h1[ML_DL_KIN_H];
    const double *w0 = p;
    const double *b0 = w0 + ML_DL_KIN_H * ML_DL_KIN_IN;
    for(int o = 0; o < ML_DL_KIN_H; o++) {
        double s = b0[o];
        const double *r = w0 + o * ML_DL_KIN_IN;
        for(int k = 0; k < ML_DL_KIN_IN; k++) {s += r[k] * xin[k];}
        h0[o] = tanh(s);
    }
    const double *w1 = b0 + ML_DL_KIN_H;
    const double *b1 = w1 + ML_DL_KIN_H * ML_DL_KIN_H;
    for(int o = 0; o < ML_DL_KIN_H; o++) {
        double s = b1[o];
        const double *r = w1 + o * ML_DL_KIN_H;
        for(int k = 0; k < ML_DL_KIN_H; k++) {s += r[k] * h0[k];}
        h1[o] = tanh(s);
    }
    const double *w2 = b1 + ML_DL_KIN_H;
    const double *b2 = w2 + ML_DL_KIN_OUT * ML_DL_KIN_H;
    for(int o = 0; o < ML_DL_KIN_OUT; o++) {
        double s = b2[o];
        const double *r = w2 + o * ML_DL_KIN_H;
        for(int k = 0; k < ML_DL_KIN_H; k++) {s += r[k] * h1[k];}
        yout[o] = s;
    }
}

#ifndef GIZMO_ML_STANDALONE_TEST
KOKKOS_INLINE_FUNCTION
static DlAncCtx dl_extract_anc_soa(int i, const double pos_i[3],
                                   int tree_ok, int tree_p_slots, int tree_n_base, int max_slot,
                                   const int *father_arr, const int *soa_fat,
                                   const Vec3<MyGravFloat> *soa_s, const MyGravFloat *soa_m,
                                   const MyFloat *soa_len, const Vec3<MyGravFloat> *soa_vs)
{
    DlAncCtx anc{};
    volatile int valid_p = (tree_ok != 0 && father_arr != nullptr && soa_s != nullptr &&
                            soa_m != nullptr && soa_len != nullptr && soa_fat != nullptr &&
                            i >= 0 && i < tree_p_slots && max_slot > 0) ? 1 : 0;
    if(valid_p == 0) {return anc;}
    const int no0 = father_arr[i];
    const int s0  = no0 - tree_n_base;
    volatile int ok0 = (no0 >= tree_n_base && s0 >= 0 && s0 < max_slot) ? 1 : 0;
    if(ok0 == 0) {return anc;}
    anc.ok0 = 1;
    double dx0 = pos_i[0] - (double)soa_s[s0][0];
    double dy0 = pos_i[1] - (double)soa_s[s0][1];
    double dz0 = pos_i[2] - (double)soa_s[s0][2];
    NEAREST_XYZ(dx0, dy0, dz0, -1);
    anc.dr0[0] = dx0; anc.dr0[1] = dy0; anc.dr0[2] = dz0;
    anc.m0 = (double)soa_m[s0];
    anc.l0 = (double)soa_len[s0];
    if(soa_vs != nullptr) {
        anc.vs0[0] = (double)soa_vs[s0][0];
        anc.vs0[1] = (double)soa_vs[s0][1];
        anc.vs0[2] = (double)soa_vs[s0][2];
    }
    const int no1 = soa_fat[s0];
    const int s1  = no1 - tree_n_base;
    volatile int ok1 = (no1 >= tree_n_base && s1 >= 0 && s1 < max_slot) ? 1 : 0;
    if(ok1 != 0) {
        anc.ok1 = 1;
        double dx1 = pos_i[0] - (double)soa_s[s1][0];
        double dy1 = pos_i[1] - (double)soa_s[s1][1];
        double dz1 = pos_i[2] - (double)soa_s[s1][2];
        NEAREST_XYZ(dx1, dy1, dz1, -1);
        anc.dr1[0] = dx1; anc.dr1[1] = dy1; anc.dr1[2] = dz1;
        anc.m1 = (double)soa_m[s1];
        anc.l1 = (double)soa_len[s1];
    }
    return anc;
}
#endif

KOKKOS_INLINE_FUNCTION
static void dl_featurize(const double v[3], const double a[3], double h_len, double cs0, double divv0,
                         int is_gas, double gk_w, double dt_phys, double v_sc, double r_sc, double jmp_f,
                         double G_val, double cf_a3inv, const DlAncCtx &anc,
                         double e1[3], double e2[3], double e3[3], double feat[ML_DL_KIN_IN])
{
    /* Galilean-invariant local velocity relative to level-0 parent octree node bulk velocity (Claude P1-7) */
    const double v_rel[3] = {
        anc.ok0 ? (v[0] - anc.vs0[0]) : v[0],
        anc.ok0 ? (v[1] - anc.vs0[1]) : v[1],
        anc.ok0 ? (v[2] - anc.vs0[2]) : v[2]
    };
    dl_build_orthonormal_frame(v_rel, a, e1, e2, e3);
    const double vn = sqrt(v_rel[0]*v_rel[0] + v_rel[1]*v_rel[1] + v_rel[2]*v_rel[2]);
    const double an = sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
    const double a_par  = a[0]*e1[0] + a[1]*e1[1] + a[2]*e1[2];
    const double a_perp = a[0]*e2[0] + a[1]*e2[1] + a[2]*e2[2];
    const double hr = (h_len / r_sc > 1.0e-6) ? (h_len / r_sc) : 1.0e-6;
    feat[0] = tanh(vn / v_sc);
    feat[1] = tanh(an * gk_w / v_sc);
    feat[2] = tanh(a_par * gk_w / v_sc);
    feat[3] = tanh(a_perp * gk_w / v_sc);
    feat[4] = tanh(0.25 * log(2.0 * jmp_f + 1.0));
    feat[5] = tanh(0.25 * log(hr));
    feat[6] = is_gas ? 1.0 : -1.0;
    feat[7] = tanh(cs0 / v_sc);
    feat[8] = tanh(divv0 * dt_phys);
    feat[9] = jmp_f;
    /* Level-0 parent octree multi-scale context (scale-free, SO(3)-invariant, comoving cf_a3inv!) */
    if(anc.ok0 && anc.m0 > 0.0 && anc.l0 > 0.0) {
        const double l_eff = (anc.l0 > h_len) ? anc.l0 : h_len;
        const double l3 = l_eff * l_eff * l_eff;
        const double om_t = sqrt(G_val * anc.m0 * cf_a3inv / l3);
        const double lr = (anc.l0 / h_len > 1.0e-6) ? (anc.l0 / h_len) : 1.0e-6;
        feat[10] = tanh((anc.dr0[0]*e1[0] + anc.dr0[1]*e1[1] + anc.dr0[2]*e1[2]) / l_eff);
        feat[11] = tanh((anc.dr0[0]*e2[0] + anc.dr0[1]*e2[1] + anc.dr0[2]*e2[2]) / l_eff);
        feat[12] = tanh(om_t * dt_phys);
        feat[13] = tanh(0.25 * log(lr));
    } else {
        feat[10] = 0.0; feat[11] = 0.0; feat[12] = 0.0; feat[13] = 0.0;
    }
    /* Level-1 grandparent octree multi-scale context */
    if(anc.ok1 && anc.m1 > 0.0 && anc.l1 > 0.0) {
        const double l_eff = (anc.l1 > h_len) ? anc.l1 : h_len;
        const double l3 = l_eff * l_eff * l_eff;
        const double om_t = sqrt(G_val * anc.m1 * cf_a3inv / l3);
        const double lr = (anc.l1 / h_len > 1.0e-6) ? (anc.l1 / h_len) : 1.0e-6;
        feat[14] = tanh((anc.dr1[0]*e1[0] + anc.dr1[1]*e1[1] + anc.dr1[2]*e1[2]) / l_eff);
        feat[15] = tanh((anc.dr1[0]*e2[0] + anc.dr1[1]*e2[1] + anc.dr1[2]*e2[2]) / l_eff);
        feat[16] = tanh(om_t * dt_phys);
        feat[17] = tanh(0.25 * log(lr));
    } else {
        feat[14] = 0.0; feat[15] = 0.0; feat[16] = 0.0; feat[17] = 0.0;
    }
}

static constexpr int ML_DL_HIST_BINS = 64;
static constexpr double ML_DL_HIST_LOG_MIN = -13.815510557964274; /* log(1e-6) */
static constexpr double ML_DL_HIST_LOG_MAX =   2.302585092994046; /* log(10.0) */

static inline void dl_hist_add(int h[ML_DL_HIST_BINS], double val)
{
    if(!std::isfinite(val)) {h[ML_DL_HIST_BINS - 1]++; return;}
    if(val <= 1.0e-6) {h[0]++; return;}
    if(val >= 10.0)   {h[ML_DL_HIST_BINS - 1]++; return;}
    const double t = (log(val) - ML_DL_HIST_LOG_MIN) / (ML_DL_HIST_LOG_MAX - ML_DL_HIST_LOG_MIN);
    int b = (int)floor(t * (double)(ML_DL_HIST_BINS - 1));
    if(b < 0) {b = 0;} else if(b >= ML_DL_HIST_BINS) {b = ML_DL_HIST_BINS - 1;}
    h[b]++;
}

static inline double dl_hist_quantile(const int h[ML_DL_HIST_BINS], double q)
{
    long long tot = 0;
    for(int b = 0; b < ML_DL_HIST_BINS; b++) {tot += h[b];}
    if(tot <= 0) {return 1.0;}
    const long long target = std::max<long long>(1, (long long)ceil(q * (double)tot));
    long long acc = 0;
    for(int b = 0; b < ML_DL_HIST_BINS; b++) {
        acc += h[b];
        if(acc >= target) {
            const double lf = ML_DL_HIST_LOG_MIN + ((double)(b + 1) / (double)ML_DL_HIST_BINS) * (ML_DL_HIST_LOG_MAX - ML_DL_HIST_LOG_MIN);
            return exp(lf);
        }
    }
    return 10.0;
}

static inline double dl_quantile(std::vector<double> &v, double q)
{
    if(v.empty()) {return 1.0;}
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1u, (size_t)floor(q * (double)(v.size() - 1u)));
    return v[idx];
}

static inline void dl_init_if_needed(void)
{
    if(g_dl_ctx.inited) {return;}
    g_dl_ctx.inited = true;
    for(int s = 0; s < ML_DL_MAX_JMP; s++) {
        g_dl_ctx.jmps[s] = DlJmpState{};
        g_dl_ctx.jmps[s].jmp = s + 1;
    }
    MlOperatorSpec sp{};
    std::snprintf(sp.name, sizeof(sp.name), "%s", "dist_kin_live");
    sp.n_slots = ML_DL_OP_SLOTS;
    sp.sample_stride = ML_DL_KIN_STRIDE;
    sp.topology_invariant = 1;
    sp.arch.in_dim = ML_DL_KIN_IN;
    sp.arch.raw_out_dim = ML_DL_KIN_OUT;
    sp.arch.val_target_dim = ML_DL_KIN_OUT;
    sp.arch.grad_target_dim = 0;
    sp.arch.n_layers = 3;
    sp.arch.head_kind = ML_HEAD_VECTOR;
    sp.arch.layers[0] = {ML_LAYER_DENSE, ML_DL_KIN_IN, ML_DL_KIN_H,  ML_ACT_TANH,   0u, 0u, 0u, 0u};
    sp.arch.layers[1] = {ML_LAYER_DENSE, ML_DL_KIN_H,  ML_DL_KIN_H,  ML_ACT_TANH,   0u, 0u, 0u, 0u};
    sp.arch.layers[2] = {ML_LAYER_DENSE, ML_DL_KIN_H,  ML_DL_KIN_OUT, ML_ACT_LINEAR, 0u, 0u, 0u, 0u};
    sp.loss.loss_kind = ML_LOSS_HUBER_ABS;
    sp.loss.huber_delta = 0.25;
    sp.loss.rel_floor = 0.1;
    sp.loss.val_weight = 1.0;
    sp.loss.grad_weight = 0.0;
    sp.opt.opt_kind = ML_OPT_ADAM;
    sp.opt.lr = 3.0e-3;
    sp.opt.weight_decay = 1.0e-5;
    sp.opt.grad_clip = 5.0;
    /* Scaled targets are divided by ML_DL_TGT_SCALE=0.05 (20x); keep Engine 1's internal scaled gate
     * non-blocking while ml_dist_live enforces exact physical p95/p99 holdout certification before use_ml_res! */
    sp.gate.tol_med = 2.00;
    sp.gate.tol_p95 = 8.00;
    sp.gate.tol_max = 40.00;
    sp.gate.min_samples_per_param = 0.05;
    sp.gate.ood_pad_frac = 0.25;
    g_dl_ctx.op_kin_id = ml_engine_register_operator(sp, false);
    if(g_dl_ctx.op_kin_id >= 0) {
        /* Uniform owner_rank = 0 across ALL MPI ranks (mandatory for ml_registry_owner_digest_matches) */
        for(int s = 0; s < ML_DL_OP_SLOTS; s++) {
            (void)ml_engine_set_slot_owner(g_dl_ctx.op_kin_id, s, 0);
        }
    }
}

static inline bool ml_dist_live_is_window_open(void)
{
    return g_dl_ctx.win_open;
}

static inline bool ml_dist_live_just_closed(void)
{
    return g_dl_ctx.just_closed_win;
}

static inline bool ml_dist_live_has_active_shadow(void)
{
    return g_dl_ctx.shadow.active;
}

static inline bool ml_dist_live_wants_vote(void)
{
    return (g_dl_ctx.win_open || g_dl_ctx.just_closed_win || g_dl_ctx.cur_jmp >= 1 ||
            g_dl_ctx.shadow.active || g_dl_ctx.stat_shadow_audits < 2);
}

static inline int ml_dist_live_maybe_promote_bin(int i, int native_bin)
{
    if(g_dl_ctx.win_open && g_dl_ctx.win_b_cut > 0 &&
       i >= 0 && (size_t)i < g_dl_ctx.is_member.size() &&
       g_dl_ctx.is_member[(size_t)i] != 0u && native_bin < g_dl_ctx.win_b_cut) {
        return g_dl_ctx.win_b_cut;
    }
    return 0;
}

#ifndef GIZMO_ML_STANDALONE_TEST
KOKKOS_INLINE_FUNCTION
static int dl_particle_has_tierb_event_dev(int i, int n_p, int n_g, double dt_phys,
                                           const struct particle_data *kp,
                                           const struct gas_cell_data *kc)
{
    if(i < 0 || i >= n_p || !((double)kp[i].Mass > 0.0)) {return 0;}
    if(kp[i].wakeup != 0) {return 1;}
    if(kp[i].Type == 0 && i < n_g) {
#ifdef GALSF
        /* Smooth continuous SF probability (p ~ Sfr*dt/m << 1) is invariant under step promotion
         * because native star_formation() uses dt(b_cut) at t_1; only veto imminent discrete SF! */
        if((double)kc[i].Sfr > 0.0 && ((double)kc[i].Sfr * dt_phys >= 0.05 * (double)kp[i].Mass)) {return 1;}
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
    (void)kc; (void)dt_phys;
    return 0;
}

static inline void dl_wrap_delta(double &dx, double &dy, double &dz)
{
#ifdef BOX_PERIODIC
    NEAREST_XYZ(dx, dy, dz, -1);
#else
    (void)dx; (void)dy; (void)dz;
#endif
}

static inline bool dl_use_gpu(void)
{
    return (!std::is_same<Kokkos::DefaultExecutionSpace::memory_space, Kokkos::HostSpace>::value &&
            gizmo_particle_storage_device_reads_in_place() && NumPart >= 1024);
}

static inline bool dl_ensure_act_bufs(int n_act)
{
    if(n_act <= 0) {return true;}
    if((size_t)n_act <= g_dl_ctx.d_act_buf_cap && g_dl_ctx.d_act_buf && g_dl_ctx.d_nb_buf) {return true;}
    if(g_dl_ctx.d_act_buf) {gizmo_gpu_free_device(g_dl_ctx.d_act_buf); g_dl_ctx.d_act_buf = nullptr;}
    if(g_dl_ctx.d_nb_buf)  {gizmo_gpu_free_device(g_dl_ctx.d_nb_buf);  g_dl_ctx.d_nb_buf  = nullptr;}
    g_dl_ctx.d_act_buf_cap = 0u;
    const size_t cap = std::max<size_t>((size_t)n_act, 4096u);
    g_dl_ctx.d_act_buf = (int *)gizmo_gpu_alloc_device(cap * sizeof(int), "ml_dl_act");
    g_dl_ctx.d_nb_buf  = (int *)gizmo_gpu_alloc_device(cap * sizeof(int), "ml_dl_nb");
    if(!g_dl_ctx.d_act_buf || !g_dl_ctx.d_nb_buf) {
        if(g_dl_ctx.d_act_buf) {gizmo_gpu_free_device(g_dl_ctx.d_act_buf); g_dl_ctx.d_act_buf = nullptr;}
        if(g_dl_ctx.d_nb_buf)  {gizmo_gpu_free_device(g_dl_ctx.d_nb_buf);  g_dl_ctx.d_nb_buf  = nullptr;}
        return false;
    }
    g_dl_ctx.d_act_buf_cap = cap;
    return true;
}

static inline bool dl_ensure_mem_pods(size_t n_mem)
{
    if(n_mem == 0u) {return true;}
    if(n_mem <= g_dl_ctx.d_mem_pods_cap && g_dl_ctx.d_mem_pods) {return true;}
    if(g_dl_ctx.d_mem_pods) {gizmo_gpu_free_device(g_dl_ctx.d_mem_pods); g_dl_ctx.d_mem_pods = nullptr; g_dl_ctx.d_mem_pods_cap = 0u;}
    const size_t cap = std::max<size_t>(n_mem, 1024u);
    g_dl_ctx.d_mem_pods = (DlLiveMemberPod *)gizmo_gpu_alloc_device(cap * sizeof(DlLiveMemberPod), "ml_dl_mpods");
    if(!g_dl_ctx.d_mem_pods) {return false;}
    g_dl_ctx.d_mem_pods_cap = cap;
    return true;
}

/* Hook 1: called in ml_superstep_prepare_and_vote() when neither primary nor CoreFlow opened a window.
 * Returns true if a LIVE Stage 3B-v1 window was opened & voted YES at t_0. */
static inline bool ml_dist_live_prepare_and_vote(int ss_mode, const int *native_bins, int n_act)
{
    g_dl_ctx.just_closed_win = false;
    if(ss_mode != 1 || All.NumCurrentTiStep <= 0 || g_dl_ctx.win_open) {return false;}
    const auto t0_clk = std::chrono::steady_clock::now();
    dl_init_if_needed();

    int bad_l = (n_act < 0 || (n_act > 0 && !native_bins)) ? 1 : 0, bad_a = 0;
    MPI_Allreduce(&bad_l, &bad_a, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(bad_a) {return false;}

    /* Compute EXACT post-Pass-1 global timebin histogram (inactive TimeBinCount + active native_bins) */
    long long loc_tb[TIMEBINS] = {0}, glob_tb[TIMEBINS] = {0};
    for(int b = All.HighestActiveTimeBin + 1; b < TIMEBINS; b++) {loc_tb[b] = (long long)TimeBinCount[b];}
    const int n_act_eff = (native_bins && n_act > 0) ? std::min(n_act, (int)ActiveParticleList.size()) : 0;
    for(int k = 0; k < n_act_eff; k++) {
        const int b = native_bins[k];
        if(b > 0 && b < TIMEBINS) {loc_tb[b]++;}
    }
    MPI_Allreduce(loc_tb, glob_tb, TIMEBINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    int b_min_occ = -1, b_max_occ = -1;
    for(int b = 1; b < TIMEBINS; b++) {
        if(glob_tb[b] > 0) {
            if(b_min_occ < 0) {b_min_occ = b;}
            b_max_occ = b;
        }
    }
    if(b_min_occ < 0 || b_max_occ <= b_min_occ) {return false;}
    const int64_t ti_now = (int64_t)All.Ti_Current;

    /* Decide between LIVE deploy vs FORWARD NATIVE SHADOW AUDIT (never rewind Ti_Current!) */
    bool want_live = false;
    int  target_jmp = 1;
    if(g_dl_ctx.cur_jmp >= 1) {
        /* Per-jmp periodic audit cadence: ONLY audit cur_jmp after cur_jmp ITSELF has executed
         * ML_DL_AUDIT_CADENCE live windows (fixes bug where jmp=1..4 windows incremented one global
         * counter and hijacked every aligned jmp=6/7 tick into 13 back-to-back audits / 0 live wins!). */
        const DlJmpState &cur_js = g_dl_ctx.jmps[g_dl_ctx.cur_jmp - 1];
        const bool need_periodic_audit = (cur_js.wins_since_audit >= ML_DL_AUDIT_CADENCE);
        const bool can_climb_idx = (g_dl_ctx.cur_jmp < ML_DL_MAX_JMP);
        const bool next_ml_ready = can_climb_idx &&
                                   (!g_dl_ctx.jmps[g_dl_ctx.cur_jmp].last_had_ml &&
                                     g_dl_ctx.jmps[g_dl_ctx.cur_jmp].train_sub > 0);
        const bool want_climb = (can_climb_idx &&
                                 g_dl_ctx.probe_cooldown <= 0 &&
                                 g_dl_ctx.tot_wins_since_climb >= 2 &&
                                 !g_dl_ctx.shadow.active &&
                                 (g_dl_ctx.jmps[g_dl_ctx.cur_jmp].audit_fail < 2 || next_ml_ready));
        if(need_periodic_audit && !g_dl_ctx.shadow.active) {
            want_live  = false;
            target_jmp = g_dl_ctx.cur_jmp;
        } else if(want_climb) {
            want_live  = false;
            target_jmp = g_dl_ctx.cur_jmp + 1;
        } else {
            want_live  = true;
            target_jmp = g_dl_ctx.cur_jmp;
        }
    } else {
        if(g_dl_ctx.shadow.active) {return false;}
        want_live  = false;
        target_jmp = 1;
    }

    /* Find highest aligned b_cut <= b_min_occ + target_jmp (step down if alignment doesn't match this tick!) */
    const int64_t ti_snap_cap = (All.Ti_nextoutput > All.Ti_Current && All.Ti_nextoutput < TIMEBASE)
                              ? (int64_t)All.Ti_nextoutput : (int64_t)TIMEBASE;
    int64_t ti_hard_cap = ti_snap_cap;
#ifdef PMGRID
    if(All.PM_Ti_endstep > All.Ti_Current && (int64_t)All.PM_Ti_endstep < ti_hard_cap) {
        ti_hard_cap = (int64_t)All.PM_Ti_endstep;
    }
#endif
    int chosen_jmp = 0, b_cut = -1;
    const bool was_audit_or_climb = (!want_live && g_dl_ctx.cur_jmp >= 1);
    const int jmp_lo = want_live ? 1 : target_jmp;
    for(int j = target_jmp; j >= jmp_lo; j--) {
        const int bc = b_min_occ + j;
        if(bc > b_max_occ || bc >= TIMEBINS - 1) {continue;}
        if(!TimeBinActive[bc]) {continue;}
        const int64_t dti = (int64_t)GET_INTEGERTIME_FROM_TIMEBIN(bc);
        if(dti <= 0 || (ti_now % dti) != 0) {continue;}
        if(ti_now + dti > ti_hard_cap) {continue;}
        if(All.MaxSizeTimestep > 0.0 && ((double)dti * All.Timebase_interval) > All.MaxSizeTimestep * (1.0 + 1.0e-9)) {continue;}
        long long nom = 0;
        for(int b = 1; b < bc; b++) {nom += glob_tb[b];}
        if(nom < 1LL) {continue;}
        if(want_live && !g_dl_ctx.jmps[j - 1].certified) {continue;}
        chosen_jmp = j;
        b_cut      = bc;
        break;
    }
    /* If a climb probe or periodic audit for cur_jmp(+1) isn't aligned on this tick, fall back to LIVE <= cur_jmp! */
    if(chosen_jmp <= 0 && was_audit_or_climb) {
        want_live = true;
        for(int j = g_dl_ctx.cur_jmp; j >= 1; j--) {
            const int bc = b_min_occ + j;
            if(bc > b_max_occ || bc >= TIMEBINS - 1) {continue;}
            if(!TimeBinActive[bc]) {continue;}
            const int64_t dti = (int64_t)GET_INTEGERTIME_FROM_TIMEBIN(bc);
            if(dti <= 0 || (ti_now % dti) != 0) {continue;}
            if(ti_now + dti > ti_hard_cap) {continue;}
            if(All.MaxSizeTimestep > 0.0 && ((double)dti * All.Timebase_interval) > All.MaxSizeTimestep * (1.0 + 1.0e-9)) {continue;}
            long long nom = 0;
            for(int b = 1; b < bc; b++) {nom += glob_tb[b];}
            if(nom < 1LL || !g_dl_ctx.jmps[j - 1].certified) {continue;}
            chosen_jmp = j;
            b_cut      = bc;
            break;
        }
    }
    if(chosen_jmp <= 0 || b_cut <= b_min_occ) {return false;}

    int64_t dti = 0, ti_end = 0;
    double df_w = 0.0, gk_w = 0.0, dt_phys = 0.0;
    long long loc_om = 0, max_rk_om = 0, sum_om_chk = 0;
    double glob_mom[3] = {0.0, 0.0, 0.0};
    const bool use_gpu = dl_use_gpu();
    bool act_uploaded = false;

    /* Single-pass Tier-B clean stepdown: if a particle in an intermediate bin b_tb in (b_min_occ, b_cut)
     * carries a Tier-B discrete event (wakeup/imminent SF/sink swallow), step b_cut down to the highest
     * aligned certified bin <= b_tb instead of throwing away the entire super-step! */
    for(int tb_attempt = 0; tb_attempt < 2; tb_attempt++) {
        dti    = (int64_t)GET_INTEGERTIME_FROM_TIMEBIN(b_cut);
        ti_end = ti_now + dti;
        df_w   = (All.ComovingIntegrationOn != 0)
               ? (double)get_drift_factor_undilated((integertime)ti_now, (integertime)ti_end)
               : ((double)dti * All.Timebase_interval);
        gk_w   = (All.ComovingIntegrationOn != 0)
               ? (double)get_gravkick_factor((integertime)ti_now, (integertime)ti_end, -1, 0)
               : ((double)dti * All.Timebase_interval);
        dt_phys = (All.ComovingIntegrationOn != 0 && All.cf_hubble_a > 0.0)
                ? (((double)dti * All.Timebase_interval) / (double)All.cf_hubble_a)
                : ((double)dti * All.Timebase_interval);
        if(!(df_w > 0.0) || !(dt_phys > 0.0) || !std::isfinite(df_w) || !std::isfinite(gk_w)) {return false;}

        loc_om = 0;
        int loc_min_tb_bin = TIMEBINS;
        double loc_mom[3] = {0.0, 0.0, 0.0};
        if(use_gpu && n_act_eff > 0 && dl_ensure_act_bufs(n_act_eff)) {
            const Kokkos::DefaultExecutionSpace ex{};
            if(!act_uploaded) {
                GIZMO_GPU_ENSURE_ALL_FRESH();
                Kokkos::deep_copy(ex,
                    Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.d_act_buf, (size_t)n_act_eff),
                    Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(ActiveParticleList.data(), (size_t)n_act_eff));
                Kokkos::deep_copy(ex,
                    Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.d_nb_buf, (size_t)n_act_eff),
                    Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(native_bins, (size_t)n_act_eff));
                act_uploaded = true;
            }
            const int *da = g_dl_ctx.d_act_buf;
            const int *dn = g_dl_ctx.d_nb_buf;
            const struct particle_data *kp = P;
            const struct gas_cell_data *kc = CellP;
            const int n_p = NumPart, n_g = N_gas;
            const int bc_cur = b_cut;
            const double dtp_cur = dt_phys;
            Kokkos::parallel_reduce("ml_dl_prep_stats_gpu", Kokkos::RangePolicy<>(ex, 0, n_act_eff),
                KOKKOS_LAMBDA(const int k, long long &lom, int &lmin_tb, double &sv2, double &sh, double &scnt) {
                    const int b = dn[k];
                    if(b <= 0 || b >= bc_cur) {return;}
                    const int i = da[k];
                    if(i < 0 || i >= n_p || !((double)kp[i].Mass > 0.0)) {return;}
                    lom++;
                    if(dl_particle_has_tierb_event_dev(i, n_p, n_g, dtp_cur, kp, kc)) {
                        if(b < lmin_tb) {lmin_tb = b;}
                    }
                    const double vx = (double)kp[i].Vel[0], vy = (double)kp[i].Vel[1], vz = (double)kp[i].Vel[2];
                    const double hi = (double)ForceSoftening_KernelRadius_P(i, kp);
                    sv2 += vx*vx + vy*vy + vz*vz;
                    sh  += (hi > 1.0e-12) ? hi : 1.0e-12;
                    scnt += 1.0;
                }, Kokkos::Sum<long long>(loc_om), Kokkos::Min<int>(loc_min_tb_bin),
                   Kokkos::Sum<double>(loc_mom[0]), Kokkos::Sum<double>(loc_mom[1]), Kokkos::Sum<double>(loc_mom[2]));
            ex.fence("ml_dl_prep_stats_done");
        } else {
            for(int k = 0; k < n_act_eff; k++) {
                const int b = native_bins[k];
                if(b <= 0 || b >= b_cut) {continue;}
                const int i = ActiveParticleList[(size_t)k];
                if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
                loc_om++;
                if(dl_particle_has_tierb_event_dev(i, NumPart, N_gas, dt_phys, P, CellP)) {
                    if(b < loc_min_tb_bin) {loc_min_tb_bin = b;}
                }
                const double v2 = (double)P[i].Vel[0]*P[i].Vel[0] + (double)P[i].Vel[1]*P[i].Vel[1] + (double)P[i].Vel[2]*P[i].Vel[2];
                const double hi = std::max(1.0e-12, (double)ForceSoftening_KernelRadius(i));
                loc_mom[0] += v2; loc_mom[1] += hi; loc_mom[2] += 1.0;
            }
        }

        max_rk_om = 0; sum_om_chk = 0;
        int glob_min_tb_bin = TIMEBINS;
        glob_mom[0] = glob_mom[1] = glob_mom[2] = 0.0;
        MPI_Allreduce(&loc_om,         &max_rk_om,       1, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_om,         &sum_om_chk,      1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_min_tb_bin, &glob_min_tb_bin, 1, MPI_INT,       MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(loc_mom,         glob_mom,         3, MPI_DOUBLE,    MPI_SUM, MPI_COMM_WORLD);

        if(glob_min_tb_bin >= b_cut) {
            if(sum_om_chk < 1LL || max_rk_om > (long long)ML_DL_MAX_RANK_MEM || !(glob_mom[2] >= 1.0)) {return false;}
            break; /* Clean! */
        }
        /* Tier-B event found in bin glob_min_tb_bin < b_cut: if live & above b_min_occ, step down cleanly! */
        if(tb_attempt == 0 && want_live && glob_min_tb_bin > b_min_occ) {
            int new_jmp = 0, new_bc = -1;
            const int max_j = std::min(chosen_jmp - 1, glob_min_tb_bin - b_min_occ);
            for(int j = max_j; j >= 1; j--) {
                const int bc = b_min_occ + j;
                if(bc > b_max_occ || bc >= TIMEBINS - 1 || !TimeBinActive[bc]) {continue;}
                const int64_t dti_c = (int64_t)GET_INTEGERTIME_FROM_TIMEBIN(bc);
                if(dti_c <= 0 || (ti_now % dti_c) != 0 || ti_now + dti_c > ti_hard_cap) {continue;}
                if(All.MaxSizeTimestep > 0.0 && ((double)dti_c * All.Timebase_interval) > All.MaxSizeTimestep * (1.0 + 1.0e-9)) {continue;}
                long long nom = 0;
                for(int b = 1; b < bc; b++) {nom += glob_tb[b];}
                if(nom < 1LL || !g_dl_ctx.jmps[j - 1].certified) {continue;}
                new_jmp = j;
                new_bc  = bc;
                break;
            }
            if(new_jmp >= 1 && new_bc > b_min_occ) {
                chosen_jmp = new_jmp;
                b_cut      = new_bc;
                continue;
            }
        }
        g_dl_ctx.stat_tierb_vetoes++;
        g_dl_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
        return false;
    }

    const double v_sc = std::max(1.0e-6, sqrt(glob_mom[0] / glob_mom[2]));
    const double r_sc = std::max(1.0e-12, glob_mom[1] / glob_mom[2]);

    if(!want_live) {
        /* Open a FORWARD NATIVE SHADOW AUDIT slot (zero TimeBin mutation; zero Ti_Current rewind!) */
        if(!g_dl_ctx.shadow.active) {
            long long cur_dec = 0, cur_rr = 0;
            ghost_exchange_topology_stamp(&cur_dec, &cur_rr);
            DlShadowSlot &sh = g_dl_ctx.shadow;
            sh.active       = true;
            sh.jmp          = chosen_jmp;
            sh.b_cut        = b_cut;
            sh.ti_beg       = ti_now;
            sh.ti_end       = ti_end;
            sh.open_decomps = cur_dec;
            sh.open_rearrs  = cur_rr;
            sh.df_w         = df_w;
            sh.gk_w         = gk_w;
            sh.dt_phys      = dt_phys;
            sh.v_scale      = v_sc;
            sh.r_scale      = r_sc;
            sh.samples.clear();
            g_dl_ctx.jmps[chosen_jmp - 1].wins_since_audit = 0;
            g_dl_ctx.tot_wins_since_climb = 0;
            if(chosen_jmp > g_dl_ctx.cur_jmp) {g_dl_ctx.probe_cooldown = 4;}
        }
        g_dl_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
        return false;
    }

    /* LIVE STAGE 3B-v1 DEPLOYMENT: collective allocation & global YES vote AT t_0! */
    int prep_ok = 1;
    try {
        if(g_dl_ctx.is_member.size() < (size_t)std::max(1, NumPart)) {
            g_dl_ctx.is_member.assign((size_t)std::max(1, NumPart), 0u);
        }
        g_dl_ctx.win_mem_idx.clear();
        g_dl_ctx.win_mem_idx.reserve((size_t)loc_om);
        for(int k = 0; k < n_act_eff; k++) {
            const int b = native_bins[k];
            if(b <= 0 || b >= b_cut) {continue;}
            const int i = ActiveParticleList[(size_t)k];
            if(i >= 0 && i < NumPart) {
                g_dl_ctx.win_mem_idx.push_back(i);
            }
        }
        if(use_gpu && !dl_ensure_mem_pods(g_dl_ctx.win_mem_idx.size())) {prep_ok = 0;}
    } catch(...) {prep_ok = 0;}
    int prep_all = 0;
    MPI_Allreduce(&prep_ok, &prep_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!prep_all) {
        g_dl_ctx.win_mem_idx.clear();
        return false;
    }

    for(int idx : g_dl_ctx.win_mem_idx) {g_dl_ctx.is_member[(size_t)idx] = 1u;}
    g_dl_ctx.win_open       = true;
    g_dl_ctx.win_armed      = false;
    g_dl_ctx.win_jmp        = chosen_jmp;
    g_dl_ctx.win_b_cut      = b_cut;
    g_dl_ctx.win_ti_beg     = ti_now;
    g_dl_ctx.win_ti_end     = ti_end;
    g_dl_ctx.win_df_w       = df_w;
    g_dl_ctx.win_gk_w       = gk_w;
    g_dl_ctx.win_dt_phys    = dt_phys;
    g_dl_ctx.win_v_scale    = v_sc;
    g_dl_ctx.win_r_scale    = r_sc;
    g_dl_ctx.win_glob_omega = sum_om_chk;
    g_dl_ctx.jmps[chosen_jmp - 1].wins_since_audit++;
    g_dl_ctx.tot_wins_since_climb++;
    if(g_dl_ctx.probe_cooldown > 0) {g_dl_ctx.probe_cooldown--;}

    g_dl_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
    return true;
}

/* Hook 2: called right after do_first_halfstep_kick() (exact KETJU chord arming!). */
static inline void ml_dist_live_arm_drift_after_opening_kick(int ss_mode, bool primary_window_active)
{
    if(ss_mode != 1 || !g_dl_ctx.inited) {return;}
    const auto t0_clk = std::chrono::steady_clock::now();
    const int64_t ti_now = (int64_t)All.Ti_Current;
    const bool use_gpu = dl_use_gpu();

    /* Branch A: LIVE Stage 3B-v1 window arming right after do_first_halfstep_kick() */
    if(g_dl_ctx.win_open && !g_dl_ctx.win_armed && ti_now == g_dl_ctx.win_ti_beg) {
        g_dl_ctx.win_armed = true;
        const int s_idx = g_dl_ctx.win_jmp - 1;
        const int n_mem = (int)g_dl_ctx.win_mem_idx.size();

        /* Acquire Engine 1 published MLP parameters ONLY when ML strictly beat baseline on shadow audit */
        std::vector<double> h_par;
        bool use_ml = false;
        if(s_idx >= 0 && s_idx < ML_DL_MAX_JMP && g_dl_ctx.jmps[s_idx].use_ml_res && g_dl_ctx.op_kin_id >= 0) {
            const int eng_slot = std::min(s_idx, ML_DL_OP_SLOTS - 1);
            MlModelLease lease{};
            if(ml_engine_acquire_lease(g_dl_ctx.op_kin_id, eng_slot, 0ULL, lease, /*host_sync_only=*/true)) {
                h_par.assign(lease.arch.n_params, 0.0);
                use_ml = ml_engine_copy_leased_params_host(lease, h_par.data(), lease.arch.n_params);
                (void)ml_engine_release_lease_raw(lease, nullptr);
            }
        }
        int use_ml_l = use_ml ? 1 : 0, use_ml_all = 0;
        MPI_Allreduce(&use_ml_l, &use_ml_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        use_ml = (use_ml_all != 0 && !h_par.empty());

        if(use_ml) {
            int dev_ok_l = 1;
            if(use_gpu) {
                const Kokkos::DefaultExecutionSpace ex{};
                if(h_par.size() > g_dl_ctx.d_mlp_params_cap || !g_dl_ctx.d_mlp_params) {
                    if(g_dl_ctx.d_mlp_params) {gizmo_gpu_free_device(g_dl_ctx.d_mlp_params);}
                    g_dl_ctx.d_mlp_params = (double *)gizmo_gpu_alloc_device(h_par.size() * sizeof(double), "ml_dl_par");
                    g_dl_ctx.d_mlp_params_cap = g_dl_ctx.d_mlp_params ? h_par.size() : 0u;
                }
                if(g_dl_ctx.d_mlp_params && (n_mem == 0 || (g_dl_ctx.d_mem_pods && dl_ensure_act_bufs(n_mem)))) {
                    Kokkos::deep_copy(ex,
                        Kokkos::View<double*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.d_mlp_params, h_par.size()),
                        Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_par.data(), h_par.size()));
                } else {
                    dev_ok_l = 0;
                }
            }
            int dev_ok_all = 0;
            MPI_Allreduce(&dev_ok_l, &dev_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            use_ml = (dev_ok_all != 0);
            if(use_ml) {g_dl_ctx.stat_ml_res_wins++;}
        }

        g_dl_ctx.win_used_ml = use_ml;
        if(use_ml) {
            const double df_w = g_dl_ctx.win_df_w, gk_w = g_dl_ctx.win_gk_w, dt_p = g_dl_ctx.win_dt_phys;
            const double v_sc = g_dl_ctx.win_v_scale, r_sc = g_dl_ctx.win_r_scale;
            const double jmp_f = 0.25 * (double)g_dl_ctx.win_jmp;
            const double G_val = (double)All.G;
            const double cf_a3inv = (All.ComovingIntegrationOn != 0 && All.cf_a3inv > 0.0) ? (double)All.cf_a3inv : 1.0;
            const int tree_ok = (gpu_gravity_tree_nodes_current_at(All.Ti_Current) != 0) ? 1 : 0;
            const struct gpu_gravity_tree_soa_t *soa = tree_ok ? gpu_gravity_tree_soa() : nullptr;
            const int soa_cap = (tree_ok && soa) ? std::min(gpu_gravity_tree_capacity(), std::min(MaxNodes, soa->nnodes)) : 0;
            const int tree_p_slots = All.TreeParticleSlots, tree_n_base = All.TreeNodeIndexBase;
            const int *father_arr = Father;
            const int *soa_fat = (soa && soa_cap > 0) ? soa->father : nullptr;
            const Vec3<MyGravFloat> *soa_s  = (soa && soa_cap > 0) ? soa->s : nullptr;
            const MyGravFloat *soa_m        = (soa && soa_cap > 0) ? soa->mass : nullptr;
            const MyFloat *soa_len          = (soa && soa_cap > 0) ? soa->len : nullptr;
            const Vec3<MyGravFloat> *soa_vs = (soa && soa_cap > 0) ? soa->node_vs : nullptr;
            double loc_dp[4] = {0.0, 0.0, 0.0, 0.0}; /* [sum m*dvx, sum m*dvy, sum m*dvz, sum m] */

            if(n_mem > 0 && use_gpu) {
                GIZMO_GPU_ENSURE_ALL_FRESH();
                const Kokkos::DefaultExecutionSpace ex{};
                Kokkos::deep_copy(ex,
                    Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.d_act_buf, (size_t)n_mem),
                    Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.win_mem_idx.data(), (size_t)n_mem));
                const int *didx = g_dl_ctx.d_act_buf;
                const double *dpar = g_dl_ctx.d_mlp_params;
                DlLiveMemberPod *dpods = g_dl_ctx.d_mem_pods;
                struct particle_data *kp = P;
                const struct gas_cell_data *kc = CellP;
                const int n_p = NumPart, n_g = N_gas;
                Kokkos::parallel_reduce("ml_dl_arm_infer_gpu", Kokkos::RangePolicy<>(ex, 0, n_mem),
                    KOKKOS_LAMBDA(const int q, double &spx, double &spy, double &spz, double &sm) {
                        const int i = didx[q];
                        DlLiveMemberPod m{};
                        m.idx = i;
                        if(i < 0 || i >= n_p || !((double)kp[i].Mass > 0.0)) {dpods[q] = m; return;}
                        m.id = (uint64_t)kp[i].ID; m.id_child = (uint64_t)kp[i].ID_child_number; m.id_gen = (uint64_t)kp[i].ID_generation;
                        m.mass = (double)kp[i].Mass;
                        double x0[3], v0[3], a0[3], e1[3], e2[3], e3[3];
                        for(int d = 0; d < 3; d++) {
                            x0[d] = (double)kp[i].Pos[d];
                            v0[d] = (double)kp[i].Vel[d];
                            double acc = (double)kp[i].GravAccel[d];
#ifdef PMGRID
                            acc += (double)kp[i].GravPM[d];
#endif
                            if(kp[i].Type == 0 && i < n_g) {acc += (double)kc[i].HydroAccel[d];}
                            a0[d] = acc;
                        }
                        const double hk = (kp[i].Type == 0 && (double)kp[i].KernelRadius > 0.0)
                                        ? (double)kp[i].KernelRadius : (double)ForceSoftening_KernelRadius_P(i, kp);
                        const double h_len = (hk > 1.0e-12) ? hk : 1.0e-12;
                        const double cs0 = (kp[i].Type == 0 && i < n_g) ? (double)kc[i].effective_soundspeed() : 0.0;
                        const double divv0 = (kp[i].Type == 0 && i < n_g) ? (double)kp[i].Particle_DivVel : 0.0;
                        const DlAncCtx anc = dl_extract_anc_soa(i, x0, tree_ok, tree_p_slots, tree_n_base, soa_cap,
                                                                father_arr, soa_fat, soa_s, soa_m, soa_len, soa_vs);
                        double xin[ML_DL_KIN_IN];
                        dl_featurize(v0, a0, h_len, cs0, divv0, (kp[i].Type == 0) ? 1 : 0,
                                     gk_w, dt_p, v_sc, r_sc, jmp_f, G_val, cf_a3inv, anc, e1, e2, e3, xin);
                        double pr[ML_DL_KIN_OUT];
                        dl_eval_mlp(dpar, xin, pr);
                        double dx_loc[3], dv_loc[3];
                        for(int d = 0; d < 3; d++) {
                            double sx = pr[d] * ML_DL_TGT_SCALE;
                            double sv = pr[3 + d] * ML_DL_TGT_SCALE;
                            if(!isfinite(sx)) {sx = 0.0;}
                            if(!isfinite(sv)) {sv = 0.0;}
                            if(sx >  0.35) {sx =  0.35;} else if(sx < -0.35) {sx = -0.35;}
                            if(sv >  0.35) {sv =  0.35;} else if(sv < -0.35) {sv = -0.35;}
                            dx_loc[d] = sx * h_len;
                            dv_loc[d] = sv * v_sc;
                        }
                        for(int d = 0; d < 3; d++) {
                            const double dx_g = dx_loc[0]*e1[d] + dx_loc[1]*e2[d] + dx_loc[2]*e3[d];
                            const double dv_g = dv_loc[0]*e1[d] + dv_loc[1]*e2[d] + dv_loc[2]*e3[d];
                            m.v_chord[d] = v0[d] + dx_g / df_w;
                            m.dv_res[d]  = dv_g;
                            m.v_pre_close[d] = v0[d] + dv_g;
                        }
                        dpods[q] = m;
                        spx += m.mass * m.dv_res[0];
                        spy += m.mass * m.dv_res[1];
                        spz += m.mass * m.dv_res[2];
                        sm  += m.mass;
                    }, Kokkos::Sum<double>(loc_dp[0]), Kokkos::Sum<double>(loc_dp[1]),
                       Kokkos::Sum<double>(loc_dp[2]), Kokkos::Sum<double>(loc_dp[3]));
            } else if(n_mem > 0) {
                g_dl_ctx.h_mem_pods.resize((size_t)n_mem);
                for(int q = 0; q < n_mem; q++) {
                    const int i = g_dl_ctx.win_mem_idx[(size_t)q];
                    DlLiveMemberPod m{};
                    m.idx = i;
                    if(i < 0 || i >= NumPart || !((double)P[i].Mass > 0.0)) {g_dl_ctx.h_mem_pods[(size_t)q] = m; continue;}
                    m.id = (uint64_t)P[i].ID; m.id_child = (uint64_t)P[i].ID_child_number; m.id_gen = (uint64_t)P[i].ID_generation;
                    m.mass = (double)P[i].Mass;
                    double v0[3], a0[3], e1[3], e2[3], e3[3];
                    for(int d = 0; d < 3; d++) {
                        v0[d] = (double)P[i].Vel[d];
                        double acc = (double)P[i].GravAccel[d];
#ifdef PMGRID
                        acc += (double)P[i].GravPM[d];
#endif
                        if(P[i].Type == 0 && i < N_gas) {acc += (double)CellP[i].HydroAccel[d];}
                        a0[d] = acc;
                    }
                    const double hk = (P[i].Type == 0 && (double)P[i].KernelRadius > 0.0)
                                    ? (double)P[i].KernelRadius : (double)ForceSoftening_KernelRadius(i);
                    const double h_len = (hk > 1.0e-12) ? hk : 1.0e-12;
                    const double cs0 = (P[i].Type == 0 && i < N_gas) ? (double)CellP[i].effective_soundspeed() : 0.0;
                    const double divv0 = (P[i].Type == 0 && i < N_gas) ? (double)P[i].Particle_DivVel : 0.0;
                    const DlAncCtx anc{};
                    double xin[ML_DL_KIN_IN];
                    dl_featurize(v0, a0, h_len, cs0, divv0, (P[i].Type == 0) ? 1 : 0,
                                 gk_w, dt_p, v_sc, r_sc, jmp_f, G_val, cf_a3inv, anc, e1, e2, e3, xin);
                    double pr[ML_DL_KIN_OUT];
                    dl_eval_mlp(h_par.data(), xin, pr);
                    double dx_loc[3], dv_loc[3];
                    for(int d = 0; d < 3; d++) {
                        double sx = std::isfinite(pr[d]) ? std::max(-0.35, std::min(0.35, pr[d] * ML_DL_TGT_SCALE)) : 0.0;
                        double sv = std::isfinite(pr[3+d]) ? std::max(-0.35, std::min(0.35, pr[3+d] * ML_DL_TGT_SCALE)) : 0.0;
                        dx_loc[d] = sx * h_len; dv_loc[d] = sv * v_sc;
                    }
                    for(int d = 0; d < 3; d++) {
                        const double dx_g = dx_loc[0]*e1[d] + dx_loc[1]*e2[d] + dx_loc[2]*e3[d];
                        const double dv_g = dv_loc[0]*e1[d] + dv_loc[1]*e2[d] + dv_loc[2]*e3[d];
                        m.v_chord[d] = v0[d] + dx_g / df_w; m.dv_res[d] = dv_g; m.v_pre_close[d] = v0[d] + dv_g;
                    }
                    g_dl_ctx.h_mem_pods[(size_t)q] = m;
                    loc_dp[0] += m.mass * m.dv_res[0]; loc_dp[1] += m.mass * m.dv_res[1];
                    loc_dp[2] += m.mass * m.dv_res[2]; loc_dp[3] += m.mass;
                }
            }
            /* Collective across ALL ranks (even ranks with n_mem == 0!) */
            double glob_dp[4] = {0.0, 0.0, 0.0, 0.0};
            MPI_Allreduce(loc_dp, glob_dp, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            const double dv_corr[3] = {
                (glob_dp[3] > 0.0) ? (glob_dp[0] / glob_dp[3]) : 0.0,
                (glob_dp[3] > 0.0) ? (glob_dp[1] / glob_dp[3]) : 0.0,
                (glob_dp[3] > 0.0) ? (glob_dp[2] / glob_dp[3]) : 0.0
            };
            if(n_mem > 0 && use_gpu) {
                const Kokkos::DefaultExecutionSpace ex{};
                DlLiveMemberPod *dpods = g_dl_ctx.d_mem_pods;
                struct particle_data *kp = P;
                const int n_p = NumPart;
                Kokkos::parallel_for("ml_dl_arm_write_gpu", Kokkos::RangePolicy<>(ex, 0, n_mem),
                    KOKKOS_LAMBDA(const int q) {
                        DlLiveMemberPod m = dpods[q];
                        const int i = m.idx;
                        if(i < 0 || i >= n_p || !(m.mass > 0.0)) {return;}
                        for(int d = 0; d < 3; d++) {
                            m.v_pre_close[d] -= dv_corr[d];
                            const double v_old = (double)kp[i].Vel[d];
                            kp[i].dp[d]  += m.mass * (m.v_chord[d] - v_old);
                            kp[i].Vel[d]  = m.v_chord[d];
                        }
                        dpods[q] = m;
                    });
                ex.fence("ml_dl_arm_write_done");
                gizmo_motion_bound_raise(g_dl_ctx.win_mem_idx.data(), n_mem);
            } else if(n_mem > 0) {
                for(int q = 0; q < n_mem; q++) {
                    DlLiveMemberPod &m = g_dl_ctx.h_mem_pods[(size_t)q];
                    const int i = m.idx;
                    if(i < 0 || i >= NumPart || !(m.mass > 0.0)) {continue;}
                    for(int d = 0; d < 3; d++) {
                        m.v_pre_close[d] -= dv_corr[d];
                        const double v_old = (double)P[i].Vel[d];
                        P[i].dp[d]  += m.mass * (m.v_chord[d] - v_old);
                        P[i].Vel[d]  = m.v_chord[d];
                    }
                }
                gizmo_motion_bound_raise(g_dl_ctx.win_mem_idx.data(), n_mem);
            }
        }
        /* Note: if !use_ml (certified KDK baseline already accurate to p95 <= 6% h), P[i].Vel from
         * do_first_halfstep_kick() IS ALREADY the exact 2nd-order KDK chord velocity (0 extra work!). */
        g_dl_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
        return;
    }

    /* Branch B: Forward native shadow audit capture at t_0 (passive, ZERO writes!) */
    if(!primary_window_active && g_dl_ctx.shadow.active && ti_now == g_dl_ctx.shadow.ti_beg && g_dl_ctx.shadow.samples.empty()) {
        DlShadowSlot &sh = g_dl_ctx.shadow;
        const int bc = sh.b_cut;
        const int n_act = (int)ActiveParticleList.size();
        std::vector<DlGpuOpenPod> pods;
        if(use_gpu && n_act > 0 && dl_ensure_act_bufs(n_act)) {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            const Kokkos::DefaultExecutionSpace ex{};
            Kokkos::deep_copy(ex,
                Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.d_act_buf, (size_t)n_act),
                Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(ActiveParticleList.data(), (size_t)n_act));
            const int *da = g_dl_ctx.d_act_buf;
            const struct particle_data *kp = P;
            const struct gas_cell_data *kc = CellP;
            const int n_p = NumPart, n_g = N_gas;
            long long loc_om = 0;
            Kokkos::parallel_reduce("ml_dl_sh_cnt", Kokkos::RangePolicy<>(ex, 0, n_act),
                KOKKOS_LAMBDA(const int k, long long &c) {
                    const int i = da[k];
                    if(i >= 0 && i < n_p && ((double)kp[i].Mass > 0.0) && (int)kp[i].TimeBin < bc) {c++;}
                }, Kokkos::Sum<long long>(loc_om));
            if(loc_om > 0) {
                const int stride = std::max(1, (int)((loc_om + ML_DL_SAMPLE_CAP - 1) / ML_DL_SAMPLE_CAP));
                int *d_pick = (int *)gizmo_gpu_alloc_device((size_t)ML_DL_SAMPLE_CAP * sizeof(int), "ml_dl_sp");
                DlGpuOpenPod *d_op = (DlGpuOpenPod *)gizmo_gpu_alloc_device((size_t)ML_DL_SAMPLE_CAP * sizeof(DlGpuOpenPod), "ml_dl_op");
                if(d_pick && d_op) {
                    const double tb_int = (double)All.Timebase_interval;
                    const double cf_hub = (All.ComovingIntegrationOn != 0 && All.cf_hubble_a > 0.0) ? (double)All.cf_hubble_a : 1.0;
                    const double gk_per_dt = (sh.dt_phys > 0.0) ? (sh.gk_w / sh.dt_phys) : 1.0;
                    const int rand_off = (stride > 1) ? (int)((uint64_t)(ti_now ^ ((int64_t)ThisTask * 2654435761LL)) % (uint64_t)stride) : 0;
                    const int tree_ok_s = (gpu_gravity_tree_nodes_current_at(All.Ti_Current) != 0) ? 1 : 0;
                    const struct gpu_gravity_tree_soa_t *soa_s_obj = tree_ok_s ? gpu_gravity_tree_soa() : nullptr;
                    const int soa_cap_s = (tree_ok_s && soa_s_obj) ? std::min(gpu_gravity_tree_capacity(), std::min(MaxNodes, soa_s_obj->nnodes)) : 0;
                    const int tp_s = All.TreeParticleSlots, tnb_s = All.TreeNodeIndexBase;
                    const int *fat_a = Father;
                    const int *sfat_s = (soa_s_obj && soa_cap_s > 0) ? soa_s_obj->father : nullptr;
                    const Vec3<MyGravFloat> *ss_s  = (soa_s_obj && soa_cap_s > 0) ? soa_s_obj->s : nullptr;
                    const MyGravFloat *sm_s        = (soa_s_obj && soa_cap_s > 0) ? soa_s_obj->mass : nullptr;
                    const MyFloat *slen_s          = (soa_s_obj && soa_cap_s > 0) ? soa_s_obj->len : nullptr;
                    const Vec3<MyGravFloat> *svs_s = (soa_s_obj && soa_cap_s > 0) ? soa_s_obj->node_vs : nullptr;
                    int n_sel = 0;
                    Kokkos::parallel_scan("ml_dl_sh_scan", Kokkos::RangePolicy<>(ex, 0, n_act),
                        KOKKOS_LAMBDA(const int k, int &upd, const bool final_pass) {
                            const int i = da[k];
                            volatile int ok = (i >= 0 && i < n_p && ((double)kp[i].Mass > 0.0) && (int)kp[i].TimeBin < bc) ? 1 : 0;
                            if(final_pass && ok != 0 && ((upd % stride) == rand_off)) {
                                const int pos = upd / stride;
                                if(pos < ML_DL_SAMPLE_CAP) {d_pick[pos] = i;}
                            }
                            upd += ok;
                        }, n_sel);
                    const int n_got = std::min(ML_DL_SAMPLE_CAP, (n_sel > rand_off) ? (1 + (n_sel - 1 - rand_off) / stride) : 0);
                    if(n_got > 0) {
                        Kokkos::parallel_for("ml_dl_sh_pack", Kokkos::RangePolicy<>(ex, 0, n_got),
                            KOKKOS_LAMBDA(const int q) {
                                const int i = d_pick[q];
                                DlGpuOpenPod o{};
                                o.id = (uint64_t)kp[i].ID; o.id_child = (uint64_t)kp[i].ID_child_number; o.id_gen = (uint64_t)kp[i].ID_generation;
                                o.slot_hint = i; o.ptype = (int)kp[i].Type; o.valid = 1;
                                for(int d = 0; d < 3; d++) {
                                    o.x0[d] = (double)kp[i].Pos[d]; o.v0[d] = (double)kp[i].Vel[d];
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
                                o.gk_loc = o.dt_loc * gk_per_dt;
                                if(kp[i].Type == 0 && i < n_g) {
                                    o.cs0 = (double)kc[i].effective_soundspeed();
                                    o.divv0 = (double)kp[i].Particle_DivVel;
                                    const double ui = (double)kc[i].InternalEnergy;
                                    o.u0 = (ui > 1.0e-30) ? ui : 1.0e-30;
                                }
                                o.anc = dl_extract_anc_soa(i, o.x0, tree_ok_s, tp_s, tnb_s, soa_cap_s,
                                                           fat_a, sfat_s, ss_s, sm_s, slen_s, svs_s);
                                d_op[q] = o;
                            });
                        pods.resize((size_t)n_got);
                        Kokkos::deep_copy(ex,
                            Kokkos::View<DlGpuOpenPod*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(pods.data(), (size_t)n_got),
                            Kokkos::View<const DlGpuOpenPod*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_op, (size_t)n_got));
                        ex.fence("ml_dl_sh_d2h");
                    }
                }
                if(d_pick) {gizmo_gpu_free_device(d_pick);}
                if(d_op)   {gizmo_gpu_free_device(d_op);}
            }
        }
        const double jmp_f = 0.25 * (double)sh.jmp;
        for(const DlGpuOpenPod &o : pods) {
            if(!o.valid) {continue;}
            DlSampleOpen rec{};
            rec.key.id = o.id; rec.key.id_child = o.id_child; rec.key.id_gen = o.id_gen;
            rec.slot_hint = o.slot_hint; rec.ptype = o.ptype;
            /* Reconstruct exact KDK half-kick velocity for promoted step b_cut:
             * v(t_0) = v_half(b_orig) - 0.5*gk_loc*a0  =>  v_half(b_cut) = v_half(b_orig) + 0.5*(gk_w - gk_loc)*a0 */
            for(int d = 0; d < 3; d++) {
                rec.x0[d]     = o.x0[d];
                rec.a0[d]     = o.a0[d];
                rec.vh_kdk[d] = o.v0[d] + 0.5 * (sh.gk_w - o.gk_loc) * o.a0[d];
            }
            rec.h_len = o.h_len; rec.dt_loc = o.dt_loc; rec.u0 = o.u0;
            const double G_s = (double)All.G;
            const double a3_s = (All.ComovingIntegrationOn != 0 && All.cf_a3inv > 0.0) ? (double)All.cf_a3inv : 1.0;
            dl_featurize(rec.vh_kdk, rec.a0, rec.h_len, o.cs0, o.divv0, (rec.ptype == 0) ? 1 : 0,
                         sh.gk_w, sh.dt_phys, sh.v_scale, sh.r_scale, jmp_f, G_s, a3_s, o.anc,
                         rec.e1, rec.e2, rec.e3, rec.feat);
            sh.samples.push_back(rec);
        }
    }
    g_dl_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
}

/* Hook 3: called in ml_superstep_close_due_windows() AT t_1 right after move_particles(),
 * BEFORE domain_Decomposition, compute_grav_accelerations, compute_hydro, and do_second_halfstep_kick! */
static inline void ml_dist_live_close_due_windows(int ss_mode)
{
    if(ss_mode != 1 || !g_dl_ctx.win_open) {return;}
    const int64_t ti_now = (int64_t)All.Ti_Current;
    if(ti_now < g_dl_ctx.win_ti_end) {return;}
    const auto t0_clk = std::chrono::steady_clock::now();

    const int s_idx = g_dl_ctx.win_jmp - 1;
    const int n_mem = (int)g_dl_ctx.win_mem_idx.size();
    const bool had_ml = g_dl_ctx.win_used_ml;

    if(n_mem > 0 && had_ml && dl_use_gpu() && g_dl_ctx.d_mem_pods) {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        const Kokkos::DefaultExecutionSpace ex{};
        const DlLiveMemberPod *dpods = g_dl_ctx.d_mem_pods;
        struct particle_data *kp = P;
        struct gas_cell_data *kc = CellP;
        const int n_p = NumPart, n_g = N_gas;
        Kokkos::parallel_for("ml_dl_close_restore_gpu", Kokkos::RangePolicy<>(ex, 0, n_mem),
            KOKKOS_LAMBDA(const int q) {
                const DlLiveMemberPod m = dpods[q];
                const int i = m.idx;
                if(i < 0 || i >= n_p || !(m.mass > 0.0)) {return;}
                if((uint64_t)kp[i].ID != m.id || (uint64_t)kp[i].ID_child_number != m.id_child ||
                   (uint64_t)kp[i].ID_generation != m.id_gen) {return;}
                for(int d = 0; d < 3; d++) {
                    const double v_old = (double)kp[i].Vel[d];
                    kp[i].dp[d]  += m.mass * (m.v_pre_close[d] - v_old);
                    kp[i].Vel[d]  = m.v_pre_close[d];
                }
                if(kp[i].Type == 0 && i < n_g) {
                    for(int d = 0; d < 3; d++) {kc[i].VelPred[d] = m.v_pre_close[d];}
                }
            });
        ex.fence("ml_dl_close_restore_done");
        gizmo_motion_bound_raise(g_dl_ctx.win_mem_idx.data(), n_mem);
    } else if(n_mem > 0 && had_ml && (int)g_dl_ctx.h_mem_pods.size() == n_mem) {
        for(int q = 0; q < n_mem; q++) {
            const DlLiveMemberPod &m = g_dl_ctx.h_mem_pods[(size_t)q];
            const int i = m.idx;
            if(i < 0 || i >= NumPart || !(m.mass > 0.0)) {continue;}
            if((uint64_t)P[i].ID != m.id || (uint64_t)P[i].ID_child_number != m.id_child ||
               (uint64_t)P[i].ID_generation != m.id_gen) {continue;}
            for(int d = 0; d < 3; d++) {
                const double v_old = (double)P[i].Vel[d];
                P[i].dp[d]  += m.mass * (m.v_pre_close[d] - v_old);
                P[i].Vel[d]  = m.v_pre_close[d];
            }
            if(P[i].Type == 0 && i < N_gas) {
                for(int d = 0; d < 3; d++) {CellP[i].VelPred[d] = m.v_pre_close[d];}
            }
        }
        gizmo_motion_bound_raise(g_dl_ctx.win_mem_idx.data(), n_mem);
    }
    g_dl_ctx.h_mem_pods.clear();

    for(int idx : g_dl_ctx.win_mem_idx) {
        if(idx >= 0 && (size_t)idx < g_dl_ctx.is_member.size()) {g_dl_ctx.is_member[(size_t)idx] = 0u;}
    }
    g_dl_ctx.win_mem_idx.clear();
    g_dl_ctx.win_open        = false;
    g_dl_ctx.win_armed       = false;
    g_dl_ctx.win_used_ml     = false;
    g_dl_ctx.just_closed_win = true;

    g_dl_ctx.stat_live_wins++;
    g_dl_ctx.stat_live_promoted += g_dl_ctx.win_glob_omega;
    g_dl_ctx.stat_syncs_skipped += (1LL << g_dl_ctx.win_jmp) - 1LL;
    if(g_dl_ctx.win_jmp > g_dl_ctx.stat_max_jmp_live) {g_dl_ctx.stat_max_jmp_live = g_dl_ctx.win_jmp;}
    if(s_idx >= 0 && s_idx < ML_DL_MAX_JMP) {
        g_dl_ctx.jmps[s_idx].live_wins++;
        g_dl_ctx.jmps[s_idx].live_promoted += g_dl_ctx.win_glob_omega;
    }

    g_dl_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
}

/* Hook 4: called in ml_superstep_before_closing_kick() — closes forward native shadow audits,
 * updates accuracy-gated jmp ladder & OOD fallback, and submits Engine 1 idle-GPU retraining! */
static inline void ml_dist_live_before_closing_kick(int ss_mode, bool primary_window_active)
{
    if(ss_mode != 1 || !g_dl_ctx.inited) {return;}
    if(primary_window_active && g_dl_ctx.shadow.active) {
        g_dl_ctx.shadow.active = false;
        g_dl_ctx.shadow.samples.clear();
        return;
    }
    DlShadowSlot &sh = g_dl_ctx.shadow;
    const int64_t ti_now = (int64_t)All.Ti_Current;
    if(!sh.active || ti_now < sh.ti_end) {return;}

    const auto t0_clk = std::chrono::steady_clock::now();
    sh.active = false;
    const bool exact_end = (ti_now == sh.ti_end);
    long long cur_dec = 0, cur_rr = 0;
    ghost_exchange_topology_stamp(&cur_dec, &cur_rr);
    const uint64_t topo_ep = ml_engine_pack_topology_epoch(cur_dec, cur_rr);
    const bool topo_chg = (cur_dec != sh.open_decomps || cur_rr != sh.open_rearrs);

    (void)ml_engine_dag_poll();
    int any_st_l = ml_engine_has_staged_publish() ? 1 : 0, any_st_a = 0;
    MPI_Allreduce(&any_st_l, &any_st_a, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(any_st_a) {(void)ml_engine_collective_publish(MPI_COMM_WORLD, topo_ep);}

    const int s_idx = sh.jmp - 1;
    if(s_idx < 0 || s_idx >= ML_DL_MAX_JMP) {sh.samples.clear(); return;}
    DlJmpState &js = g_dl_ctx.jmps[s_idx];

    std::vector<double> cpar;
    bool has_ml = false;
    if(g_dl_ctx.op_kin_id >= 0) {
        const int eng_slot = std::min(s_idx, ML_DL_OP_SLOTS - 1);
        MlModelLease lease{};
        if(ml_engine_acquire_lease(g_dl_ctx.op_kin_id, eng_slot, 0ULL, lease, /*host_sync_only=*/true)) {
            cpar.assign(lease.arch.n_params, 0.0);
            has_ml = ml_engine_copy_leased_params_host(lease, cpar.data(), lease.arch.n_params);
            (void)ml_engine_release_lease_raw(lease, nullptr);
        }
    }

    const int nsamp = (int)sh.samples.size();
    std::vector<double> loc_ex_b, loc_ev_b, loc_ex_m, loc_ev_m;
    if(exact_end && !topo_chg && nsamp > 0 && dl_use_gpu()) {
        std::vector<int> q_idx((size_t)nsamp);
        for(int q = 0; q < nsamp; q++) {q_idx[(size_t)q] = sh.samples[(size_t)q].slot_hint;}
        std::vector<DlGpuClosePod> cpods((size_t)nsamp);
        GIZMO_GPU_ENSURE_ALL_FRESH();
        const Kokkos::DefaultExecutionSpace ex{};
        int *d_qi = (int *)gizmo_gpu_alloc_device((size_t)nsamp * sizeof(int), "ml_dl_qi");
        DlGpuClosePod *d_cp = (DlGpuClosePod *)gizmo_gpu_alloc_device((size_t)nsamp * sizeof(DlGpuClosePod), "ml_dl_cp");
        if(d_qi && d_cp) {
            Kokkos::deep_copy(ex,
                Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_qi, (size_t)nsamp),
                Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(q_idx.data(), (size_t)nsamp));
            const struct particle_data *kp = P;
            const struct gas_cell_data *kc = CellP;
            const int n_p = NumPart, n_g = N_gas;
            Kokkos::parallel_for("ml_dl_sh_close_gpu", Kokkos::RangePolicy<>(ex, 0, nsamp),
                KOKKOS_LAMBDA(const int q) {
                    const int i = d_qi[q];
                    DlGpuClosePod o{};
                    if(i >= 0 && i < n_p && ((double)kp[i].Mass > 0.0)) {
                        o.id = (uint64_t)kp[i].ID; o.id_child = (uint64_t)kp[i].ID_child_number; o.id_gen = (uint64_t)kp[i].ID_generation;
                        o.ptype = (int)kp[i].Type; o.valid = 1;
                        for(int d = 0; d < 3; d++) {
                            o.x1[d] = (double)kp[i].Pos[d]; o.v1[d] = (double)kp[i].Vel[d];
                            double acc = (double)kp[i].GravAccel[d];
#ifdef PMGRID
                            acc += (double)kp[i].GravPM[d];
#endif
                            if(kp[i].Type == 0 && i < n_g) {acc += (double)kc[i].HydroAccel[d];}
                            o.a1[d] = acc;
                        }
                        o.u1 = (kp[i].Type == 0 && i < n_g) ? (double)kc[i].InternalEnergy : 0.0;
                    }
                    d_cp[q] = o;
                });
            Kokkos::deep_copy(ex,
                Kokkos::View<DlGpuClosePod*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(cpods.data(), (size_t)nsamp),
                Kokkos::View<const DlGpuClosePod*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cp, (size_t)nsamp));
            ex.fence("ml_dl_sh_cp_d2h");
        }
        if(d_qi) {gizmo_gpu_free_device(d_qi);}
        if(d_cp) {gizmo_gpu_free_device(d_cp);}

        for(int q = 0; q < nsamp; q++) {
            const DlSampleOpen &rec = sh.samples[(size_t)q];
            const DlGpuClosePod &cp = cpods[(size_t)q];
            if(!cp.valid || cp.id != rec.key.id || cp.id_child != rec.key.id_child ||
               cp.id_gen != rec.key.id_gen || cp.ptype != rec.ptype) {continue;}

            /* Compare exact native pre-closing-kick (x1, v1) vs single coarse KDK step (x0 + vh_kdk*df_w, vh_kdk) */
            double rx = cp.x1[0] - (rec.x0[0] + rec.vh_kdk[0] * sh.df_w);
            double ry = cp.x1[1] - (rec.x0[1] + rec.vh_kdk[1] * sh.df_w);
            double rz = cp.x1[2] - (rec.x0[2] + rec.vh_kdk[2] * sh.df_w);
            dl_wrap_delta(rx, ry, rz);
            /* Native v1 at before_closing_kick is missing 0.5*gk_loc*a1, while promoted step will add 0.5*gk_w*a1 */
            const double gk_diff = 0.5 * (sh.gk_w - rec.dt_loc * ((sh.dt_phys > 0.0) ? (sh.gk_w / sh.dt_phys) : 1.0));
            const double rvx = (cp.v1[0] - gk_diff * cp.a1[0]) - rec.vh_kdk[0];
            const double rvy = (cp.v1[1] - gk_diff * cp.a1[1]) - rec.vh_kdk[1];
            const double rvz = (cp.v1[2] - gk_diff * cp.a1[2]) - rec.vh_kdk[2];

            const double ex_b = sqrt(rx*rx + ry*ry + rz*rz) / rec.h_len;
            const double ev_b = sqrt(rvx*rvx + rvy*rvy + rvz*rvz) / sh.v_scale;
            if(std::isfinite(ex_b) && std::isfinite(ev_b)) {
                loc_ex_b.push_back(ex_b);
                loc_ev_b.push_back(ev_b);
            }
            const double tgt[6] = {
                (rx*rec.e1[0] + ry*rec.e1[1] + rz*rec.e1[2]) / rec.h_len,
                (rx*rec.e2[0] + ry*rec.e2[1] + rz*rec.e2[2]) / rec.h_len,
                (rx*rec.e3[0] + ry*rec.e3[1] + rz*rec.e3[2]) / rec.h_len,
                (rvx*rec.e1[0] + rvy*rec.e1[1] + rvz*rec.e1[2]) / sh.v_scale,
                (rvx*rec.e2[0] + rvy*rec.e2[1] + rvz*rec.e2[2]) / sh.v_scale,
                (rvx*rec.e3[0] + rvy*rec.e3[1] + rvz*rec.e3[2]) / sh.v_scale
            };
            if(has_ml) {
                double pred[ML_DL_KIN_OUT] = {0.0};
                dl_eval_mlp(cpar.data(), rec.feat, pred);
                const double dx0 = tgt[0] - pred[0] * ML_DL_TGT_SCALE;
                const double dx1 = tgt[1] - pred[1] * ML_DL_TGT_SCALE;
                const double dx2 = tgt[2] - pred[2] * ML_DL_TGT_SCALE;
                const double dv0 = tgt[3] - pred[3] * ML_DL_TGT_SCALE;
                const double dv1 = tgt[4] - pred[4] * ML_DL_TGT_SCALE;
                const double dv2 = tgt[5] - pred[5] * ML_DL_TGT_SCALE;
                const double ex_m = sqrt(dx0*dx0 + dx1*dx1 + dx2*dx2);
                const double ev_m = sqrt(dv0*dv0 + dv1*dv1 + dv2*dv2);
                if(std::isfinite(ex_m) && std::isfinite(ev_m)) {
                    loc_ex_m.push_back(ex_m);
                    loc_ev_m.push_back(ev_m);
                }
            }
            bool fin_ok = true;
            for(int d = 0; d < 6; d++) {if(!std::isfinite(tgt[d]) || fabs(tgt[d]) > 10.0) {fin_ok = false; break;}}
            if(fin_ok && js.train_n_rows < 1024) {
                for(int d = 0; d < ML_DL_KIN_IN; d++) {js.train_rows.push_back(rec.feat[d]);}
                for(int d = 0; d < ML_DL_KIN_OUT; d++) {js.train_rows.push_back(tgt[d] / ML_DL_TGT_SCALE);}
                js.train_rows.push_back(1.0);
                js.train_n_rows++;
            }
        }
    }
    sh.samples.clear();

    /* Collectively merge rank-invariant global 64-bin log-spaced error histograms via MPI_SUM */
    int loc_n_b = (int)loc_ex_b.size(), glob_n_b = 0;
    MPI_Allreduce(&loc_n_b, &glob_n_b, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if(glob_n_b >= 1) {
        int loc_h[4 * ML_DL_HIST_BINS] = {0}, glob_h[4 * ML_DL_HIST_BINS] = {0};
        for(double v : loc_ex_b) {dl_hist_add(loc_h + 0 * ML_DL_HIST_BINS, v);}
        for(double v : loc_ev_b) {dl_hist_add(loc_h + 1 * ML_DL_HIST_BINS, v);}
        for(double v : loc_ex_m) {dl_hist_add(loc_h + 2 * ML_DL_HIST_BINS, v);}
        for(double v : loc_ev_m) {dl_hist_add(loc_h + 3 * ML_DL_HIST_BINS, v);}
        MPI_Allreduce(loc_h, glob_h, 4 * ML_DL_HIST_BINS, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        const double glob_p95[4] = {
            dl_hist_quantile(glob_h + 0 * ML_DL_HIST_BINS, 0.95),
            dl_hist_quantile(glob_h + 1 * ML_DL_HIST_BINS, 0.95),
            dl_hist_quantile(glob_h + 2 * ML_DL_HIST_BINS, 0.95),
            dl_hist_quantile(glob_h + 3 * ML_DL_HIST_BINS, 0.95)
        };
        int has_ml_l = (has_ml && !loc_ex_m.empty()) ? 1 : 0, has_ml_any = 0;
        MPI_Allreduce(&has_ml_l, &has_ml_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);

        g_dl_ctx.stat_shadow_audits++;
        js.audit_wins++;
        js.last_base_p95x = glob_p95[0];
        js.last_base_p95v = glob_p95[1];
        if(has_ml_any) {
            if(!js.last_had_ml) {js.audit_fail = 0; js.last_had_ml = 1;}
            js.last_ml_p95x = glob_p95[2];
            js.last_ml_p95v = glob_p95[3];
            js.use_ml_res   = ((glob_p95[2] < glob_p95[0] || glob_p95[3] < glob_p95[1]) &&
                               glob_p95[2] <= glob_p95[0] * 1.05 && glob_p95[3] <= glob_p95[1] * 1.05);
        } else {
            js.use_ml_res = false;
        }
        const double eff_x = js.use_ml_res ? js.last_ml_p95x : js.last_base_p95x;
        const double eff_v = js.use_ml_res ? js.last_ml_p95v : js.last_base_p95v;

        if(eff_x <= ML_DL_CERT_P95_X && eff_v <= ML_DL_CERT_P95_V) {
            js.certified = true;
            js.audit_pass++;
            if(sh.jmp > g_dl_ctx.cur_jmp) {g_dl_ctx.cur_jmp = sh.jmp;}
        } else {
            js.audit_fail++;
            if(eff_x > ML_DL_OOD_P95_X || eff_v > ML_DL_OOD_P95_V) {
                js.certified = false;
                if(sh.jmp == g_dl_ctx.cur_jmp && g_dl_ctx.cur_jmp > 0) {
                    g_dl_ctx.cur_jmp--;
                    g_dl_ctx.stat_ood_stepdowns++;
                }
            }
        }
    }

    /* Submit ONE Engine 1 idle-GPU job on Rank 0 ONLY when no dist_kin_live slot has pending work
     * (prevents self-preemption where re-submitting restarted in-flight jobs at step 80/128 -> done=0!),
     * at priority 0.5 << ml_op_cooling 6.0 and quantum_steps=2 so every tiny idle window fits! */
    int glob_tr = 0;
    MPI_Allreduce(&js.train_n_rows, &glob_tr, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    int any_dl_busy = 0;
    if(ThisTask == 0 && g_dl_ctx.op_kin_id >= 0) {
        for(int ss = 0; ss < ML_DL_OP_SLOTS; ss++) {
            MlDagSlotStatus st{};
            if(ml_engine_dag_get_slot_status(g_dl_ctx.op_kin_id, ss, st) && ml_dag_slot_has_pending_work(st)) {
                any_dl_busy = 1;
                break;
            }
        }
    }
    MPI_Bcast(&any_dl_busy, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(g_dl_ctx.op_kin_id >= 0 && !any_dl_busy && glob_tr >= 256 && js.train_sub < 6) {
        const int eng_slot = std::min(s_idx, ML_DL_OP_SLOTS - 1);
        int n_ranks = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &n_ranks);
        const int loc_d = (int)js.train_rows.size();
        std::vector<int> rcnt, rdisp;
        if(ThisTask == 0) {rcnt.assign((size_t)n_ranks, 0); rdisp.assign((size_t)n_ranks, 0);}
        MPI_Gather(&loc_d, 1, MPI_INT, ThisTask == 0 ? rcnt.data() : nullptr, 1, MPI_INT, 0, MPI_COMM_WORLD);
        int tot_d = 0;
        if(ThisTask == 0) {for(int rk = 0; rk < n_ranks; rk++) {rdisp[(size_t)rk] = tot_d; tot_d += rcnt[(size_t)rk];}}
        std::vector<double> all_tr;
        if(ThisTask == 0) {all_tr.resize((size_t)std::max(1, tot_d), 0.0);}
        MPI_Gatherv(js.train_rows.empty() ? nullptr : js.train_rows.data(), loc_d, MPI_DOUBLE,
                    ThisTask == 0 ? all_tr.data() : nullptr,
                    ThisTask == 0 ? rcnt.data() : nullptr,
                    ThisTask == 0 ? rdisp.data() : nullptr, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        int sub_ok = 0;
        if(ThisTask == 0) {
            const int n_all = std::min(2048, tot_d / ML_DL_KIN_STRIDE);
            if(n_all >= 256) {
                std::vector<uint64_t> skeys((size_t)n_all);
                for(int q = 0; q < n_all; q++) {skeys[(size_t)q] = (uint64_t)q + 1ULL;}
                if(ml_engine_stage_samples_host(g_dl_ctx.op_kin_id, eng_slot, all_tr.data(),
                                                skeys.data(), nullptr, n_all, false)) {
                    MlDagRequest req{};
                    req.topology_epoch = topo_ep;
                    req.split_seed     = 0x3b1000ULL + (uint64_t)(s_idx * 100 + js.train_sub);
                    req.total_steps    = 128;
                    req.quantum_steps  = 16;
                    req.priority       = 2.0;
                    req.warm_start     = (js.train_sub > 0) ? 1 : 0;
                    req.local_only     = 0;
                    req.meta.valid     = 1;
                    for(int d = 0; d < ML_DL_KIN_IN; d++) {req.meta.in_min[d] = -2.0; req.meta.in_max[d] = 2.0;}
                    if(ml_engine_dag_submit(g_dl_ctx.op_kin_id, eng_slot, req) != 0ULL) {sub_ok = 1;}
                }
            }
        }
        MPI_Bcast(&sub_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if(sub_ok) {
            js.train_sub++;
            js.train_rows.clear();
            js.train_n_rows = 0;
        }
    }

    g_dl_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
}

static inline void ml_dist_live_finalize_and_report(void)
{
    if(!g_dl_ctx.inited) {return;}
    if(g_dl_ctx.d_mem_pods)   {gizmo_gpu_free_device(g_dl_ctx.d_mem_pods);   g_dl_ctx.d_mem_pods   = nullptr; g_dl_ctx.d_mem_pods_cap   = 0u;}
    if(g_dl_ctx.d_act_buf)    {gizmo_gpu_free_device(g_dl_ctx.d_act_buf);    g_dl_ctx.d_act_buf    = nullptr;}
    if(g_dl_ctx.d_nb_buf)     {gizmo_gpu_free_device(g_dl_ctx.d_nb_buf);     g_dl_ctx.d_nb_buf     = nullptr; g_dl_ctx.d_act_buf_cap    = 0u;}
    if(g_dl_ctx.d_mlp_params) {gizmo_gpu_free_device(g_dl_ctx.d_mlp_params); g_dl_ctx.d_mlp_params = nullptr; g_dl_ctx.d_mlp_params_cap = 0u;}

    double max_oh_ms = 0.0;
    MPI_Reduce(&g_dl_ctx.overhead_ms_tot, &max_oh_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if(ThisTask == 0 && (g_dl_ctx.stat_live_wins > 0 || g_dl_ctx.stat_shadow_audits > 0 || g_dl_ctx.stat_tierb_vetoes > 0)) {
        printf("ML_DIST_FLOW_LIVE summary (Stage 3B-v1 KETJU-contract GPU): live_wins=%lld ml_res_wins=%lld "
               "promoted=%lld syncs_skipped=%lld max_jmp=%d cur_jmp=%d audits=%lld ood_stepdowns=%lld "
               "tierb_vetoes=%lld maxrank_oh=%.2f ms\n",
               g_dl_ctx.stat_live_wins, g_dl_ctx.stat_ml_res_wins,
               g_dl_ctx.stat_live_promoted, g_dl_ctx.stat_syncs_skipped,
               g_dl_ctx.stat_max_jmp_live, g_dl_ctx.cur_jmp,
               g_dl_ctx.stat_shadow_audits, g_dl_ctx.stat_ood_stepdowns,
               g_dl_ctx.stat_tierb_vetoes, max_oh_ms);
        for(int s = 0; s < ML_DL_MAX_JMP; s++) {
            const DlJmpState &js = g_dl_ctx.jmps[s];
            if(js.audit_wins <= 0 && js.live_wins <= 0) {continue;}
            printf("  jmp=%d cert=%d ml_res=%d live_wins=%lld prom=%lld audits=%d(pass=%d/fail=%d) "
                   "base_p95(x=%.3e,v=%.3e) ml_p95(x=%.3e,v=%.3e)\n",
                   js.jmp, js.certified ? 1 : 0, js.use_ml_res ? 1 : 0,
                   js.live_wins, js.live_promoted, js.audit_wins, js.audit_pass, js.audit_fail,
                   js.last_base_p95x, js.last_base_p95v, js.last_ml_p95x, js.last_ml_p95v);
        }
        fflush(stdout);
    }
}
#else
static inline bool ml_dist_live_prepare_and_vote(int, const int *, int) {return false;}
static inline void ml_dist_live_arm_drift_after_opening_kick(int, bool) {}
static inline void ml_dist_live_close_due_windows(int) {}
static inline void ml_dist_live_before_closing_kick(int, bool) {}
static inline void ml_dist_live_finalize_and_report(void) {}
#endif

} // namespace ml_dist_live

#endif /* GIZMO_ML_DIST_FLOW_LIVE_H */
