/* ============================================================================
 * GIZMO-ML Distributed Selective Hierarchy Promotion & Flow-Map Super-Stepper
 * (`src/ml/ml_dist_flow_live.h`, included by `src/ml/ml_superstep.cc`)
 *
 *   - ZERO hardcoded radii, particle-type assumptions, or compile-flag refusals
 *   - GPU-resident HBM3e O(N_active) path (zero host HMM faults on P[] in hot path)
 *   - Post-assign selective promotion with per-particle uncovered-physics headroom:
 *       1) post_assign_vote(t_0): selective eligibility + unique-key filtering + splice
 *       2) arm_drift_after_opening_kick(t_0): infers optional SO(3) flow-map residual
 *          (dx_res, dv_res) into win_members[] without mutating P[p].Vel at t_0
 *       3) on_wakeup / rearrange / domain_decomp: ID-keyed member tracking & O(1) abort
 *       4) close_due_windows(t_1): applies zero-sum COM+momentum projected (dx_res, dv_res)
 *          BEFORE native boundary handling, tree/index sync, gravity, hydro, and closing kick
 *   - Forward native shadow audit every N_audit=12 windows (zero Ti_Current rewind):
 *       strict window-level holdout accuracy gating, dynamic jmp ladder (1..8 = 2x..256x),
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
constexpr int ML_DL_MIN_CERT_N    = 16;     /* minimum shadow samples per individual jump depth j */
constexpr int ML_DL_HIST_BINS     = 64;
constexpr double ML_DL_HIST_LOG_MIN = -13.815510557964274; /* log(1e-6) */
constexpr double ML_DL_HIST_LOG_MAX =   2.302585092994046; /* log(10.0) */

/* 18 scale-free Galilean-invariant multi-scale features -> 48 -> 48 -> 6
 * (3,558 params <= 4,096 ML_MAX_ONLINE_PARAMS; uses Engine 1's L2-backed cooperative-warp path). */
constexpr int ML_DL_KIN_IN        = 18;
constexpr int ML_DL_KIN_H         = 48;
constexpr int ML_DL_KIN_OUT       = 6;
constexpr int ML_DL_KIN_STRIDE    = ML_DL_KIN_IN + ML_DL_KIN_OUT + 1; /* 25 <= 32 */
constexpr double ML_DL_TGT_SCALE  = 0.05;
constexpr double ML_DL_RES_CLAMP  = 0.35;

/* Shared host/device residual scaling and clamp used identically by certification and deployment. */
KOKKOS_INLINE_FUNCTION
static double dl_clamp_scaled_res(double raw)
{
    const double v = raw * ML_DL_TGT_SCALE;
    if(!isfinite(v)) {return 0.0;}
    if(v >  ML_DL_RES_CLAMP) {return  ML_DL_RES_CLAMP;}
    if(v < -ML_DL_RES_CLAMP) {return -ML_DL_RES_CLAMP;}
    return v;
}

/* Strict window-level holdout gates (p95 across all sampled particles in Omega(b_cut)) */
constexpr double ML_DL_CERT_P95_X = 0.06;   /* <= 6% of smoothing/softening length */
constexpr double ML_DL_CERT_P95_V = 0.15;   /* <= 15% of characteristic velocity */
constexpr double ML_DL_OOD_P95_X  = 0.10;   /* OOD step-down threshold */
constexpr double ML_DL_OOD_P95_V  = 0.25;

struct DlSampleOpen {
    MlParticleKey key{};
    int           slot_hint = -1;
    int           ptype     = 0;
    int           orig_bin  = 0;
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
    int      slot_hint, ptype, valid, has_ev, orig_bin;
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
    uint64_t id = 0ULL, id_child = 0ULL, id_gen = 0ULL;
    int      idx      = -1;
    uint8_t  aborted  = 0u;
    uint8_t  consumed = 0u;
    uint8_t  is_gas   = 0u;
    uint8_t  pad      = 0u;
    double   dx_res[3] = {0.0, 0.0, 0.0};
    double   dv_res[3] = {0.0, 0.0, 0.0};
    double   mass      = 0.0;
    double   h_len     = 1.0;
};

struct DlSpliceRow {
    uint64_t id, id_child, id_gen;
    int      idx, binold, ptype, pad;
    double   mass, sfr, sink_mass, sink_mdot;
};

struct DlUniqueKeyEntry {
    uint64_t id, ch, gn;
    int      src_rank, src_pos;
};

struct DlShKeyEntry {
    uint64_t id, ch, gn;
    int      src_rank, src_q;
};

struct DlShRoutedPod {
    int           src_q;
    DlGpuClosePod pod;
};

KOKKOS_INLINE_FUNCTION
static int dl_sh_key_find(const DlShKeyEntry *keys, int n_keys, uint64_t id, uint64_t ch, uint64_t gn)
{
    int lo = 0, hi = n_keys;
    while(lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        const DlShKeyEntry &k = keys[mid];
        if(k.id < id || (k.id == id && (k.ch < ch || (k.ch == ch && k.gn < gn)))) {
            lo = mid + 1;
        } else if(k.id == id && k.ch == ch && k.gn == gn) {
            return mid;
        } else {
            hi = mid;
        }
    }
    return -1;
}

static inline void dl_alltoallv_pod(const void *sbuf, const int *scnt, const int *sdisp,
                                    void *rbuf, const int *rcnt, const int *rdisp,
                                    size_t elem_bytes, MPI_Comm comm)
{
    MPI_Datatype dt;
    MPI_Type_contiguous((int)elem_bytes, MPI_BYTE, &dt);
    MPI_Type_commit(&dt);
    MPI_Alltoallv(sbuf, scnt, sdisp, dt, rbuf, rcnt, rdisp, dt, comm);
    MPI_Type_free(&dt);
}

static inline void dl_allgatherv_pod(const void *sbuf, int scnt,
                                     void *rbuf, const int *rcnt, const int *rdisp,
                                     size_t elem_bytes, MPI_Comm comm)
{
    MPI_Datatype dt;
    MPI_Type_contiguous((int)elem_bytes, MPI_BYTE, &dt);
    MPI_Type_commit(&dt);
    MPI_Allgatherv(sbuf, scnt, dt, rbuf, rcnt, rdisp, dt, comm);
    MPI_Type_free(&dt);
}

KOKKOS_INLINE_FUNCTION
static uint64_t dl_hash_key(uint64_t id, uint64_t ch, uint64_t gn)
{
    uint64_t x = id ^ (ch * 0x9e3779b97f4a7c15ULL) ^ (gn * 0xbf58476d1ce4e5b9ULL);
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

struct DlKeyHash {
    size_t operator()(const MlParticleKey &k) const noexcept {
        return (size_t)dl_hash_key(k.id, k.id_child, k.id_gen);
    }
};

struct DlKeyEq {
    bool operator()(const MlParticleKey &a, const MlParticleKey &b) const noexcept {
        return a.id == b.id && a.id_child == b.id_child && a.id_gen == b.id_gen;
    }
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
    int       pend_hist[4 * ML_DL_HIST_BINS] = {0};
    int       pend_n         = 0;
    int       pend_ml_n      = 0;
    int       pend_has_ml    = -1;
    uint64_t  pend_gen       = 0ULL;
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
    std::vector<int>          elig_indices;
    std::vector<DlSampleOpen> samples;
};

struct DlCtx {
    bool      inited             = false;
    int       op_kin_id          = -1;
    int       cur_jmp            = 0; /* largest contiguous certified prefix 1..cur_jmp */
    int       tot_wins_since_climb = 0;
    int       probe_cooldown     = 0;
    int64_t   last_empty_ti[TIMEBINS];

    /* Live super-step window state (at most one active window at a time) */
    bool      win_open           = false;
    bool      win_armed          = false;
    bool      win_used_ml        = false;
    bool      win_ml_ready       = false;
    bool      just_closed_win    = false;
    std::vector<double> win_h_par;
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
    std::vector<DlLiveMemberPod> win_members;     /* ID-keyed member records surviving rearrange & decomp */
    std::vector<int32_t>         slot_to_win_mem; /* O(1) slot -> win_members index (-1 = not member) */
    DlLiveMemberPod             *d_mem_pods       = nullptr;
    size_t                       d_mem_pods_cap   = 0u;
    DlSpliceRow                 *d_srows          = nullptr;
    size_t                       d_srows_cap      = 0u;
    int                         *d_sp_buf         = nullptr;
    size_t                       d_sp_buf_cap     = 0u;
    int                         *d_act_buf        = nullptr;
    int                         *d_nb_buf         = nullptr;
    size_t                       d_act_buf_cap    = 0u;
    double                      *d_mlp_params     = nullptr;
    size_t                       d_mlp_params_cap = 0u;

    DlJmpState   jmps[ML_DL_MAX_JMP];
    DlShadowSlot shadow;

    /* Telemetry */
    double    overhead_ms_tot       = 0.0;
    long long stat_live_wins        = 0;
    long long stat_ml_res_wins      = 0;
    long long stat_live_promoted    = 0;
    long long stat_syncs_skipped    = 0;
    long long stat_syncs_removed    = 0;
    long long stat_shadow_audits    = 0;
    long long stat_ood_stepdowns    = 0;
    long long stat_tierb_vetoes     = 0;
    long long stat_dup_key_vetoes   = 0;
    long long stat_midwin_aborts    = 0;
    long long stat_members_consumed = 0;
    long long stat_members_lost     = 0;
    long long stat_f_adm_sync_num   = 0;
    long long stat_f_adm_sync_den   = 0;
    long long stat_act_before_tot   = 0;
    long long stat_act_after_tot    = 0;
    int       stat_max_jmp_live     = 0;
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
    /* Galilean-invariant local velocity relative to level-0 parent octree node bulk velocity */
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
    for(int b = 0; b < TIMEBINS; b++) {g_dl_ctx.last_empty_ti[b] = -1;}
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

#ifndef GIZMO_ML_STANDALONE_TEST
KOKKOS_INLINE_FUNCTION
static int dl_particle_has_tierb_event_dev(int i, int n_p, int n_g,
                                           double dt_phys, double sfr_to_code,
                                           const struct particle_data *kp,
                                           const struct gas_cell_data *kc)
{
    if(i < 0 || i >= n_p || !((double)kp[i].Mass > 0.0)) {return 1;}
    if(kp[i].wakeup != 0) {return 1;}
    if(kp[i].Type == 0 && i < n_g) {
#ifdef GALSF
        if((double)kc[i].Sfr > 0.0 && ((double)kc[i].Sfr * sfr_to_code * dt_phys >= 0.05 * (double)kp[i].Mass)) {return 1;}
#endif
#ifdef SINK_THERMALFEEDBACK
        if((double)kc[i].Injected_Sink_Energy != 0.0) {return 1;}
#endif
    }
#ifdef SINK_PARTICLES
    if(kp[i].SwallowID != 0) {return 1;}
#endif
    (void)dt_phys; (void)sfr_to_code; (void)kc;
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
    const size_t cap = std::max<size_t>((size_t)n_act, 4096u);
    if(!gizmo_device_has_room(cap * 2u * sizeof(int), 0.25)) {return false;}
    if(g_dl_ctx.d_act_buf) {gizmo_gpu_free_device(g_dl_ctx.d_act_buf); g_dl_ctx.d_act_buf = nullptr;}
    if(g_dl_ctx.d_nb_buf)  {gizmo_gpu_free_device(g_dl_ctx.d_nb_buf);  g_dl_ctx.d_nb_buf  = nullptr;}
    g_dl_ctx.d_act_buf_cap = 0u;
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
    const size_t cap = std::max<size_t>(n_mem, 1024u);
    if(!gizmo_device_has_room(cap * sizeof(DlLiveMemberPod), 0.25)) {return false;}
    if(g_dl_ctx.d_mem_pods) {gizmo_gpu_free_device(g_dl_ctx.d_mem_pods); g_dl_ctx.d_mem_pods = nullptr; g_dl_ctx.d_mem_pods_cap = 0u;}
    g_dl_ctx.d_mem_pods = (DlLiveMemberPod *)gizmo_gpu_alloc_device(cap * sizeof(DlLiveMemberPod), "ml_dl_mpods");
    if(!g_dl_ctx.d_mem_pods) {return false;}
    g_dl_ctx.d_mem_pods_cap = cap;
    return true;
}

static inline bool dl_ensure_srows(size_t n_rows)
{
    if(n_rows == 0u) {return true;}
    const bool need_shrink = (g_dl_ctx.d_srows_cap > 65536u && n_rows < g_dl_ctx.d_srows_cap / 4u);
    if(!need_shrink && n_rows <= g_dl_ctx.d_srows_cap && g_dl_ctx.d_srows) {return true;}
    const size_t cap = std::max<size_t>(n_rows, 1024u);
    if(g_dl_ctx.d_srows) {gizmo_gpu_free_device(g_dl_ctx.d_srows); g_dl_ctx.d_srows = nullptr; g_dl_ctx.d_srows_cap = 0u;}
    if(!gizmo_device_has_room(cap * sizeof(DlSpliceRow), 0.25)) {return false;}
    g_dl_ctx.d_srows = (DlSpliceRow *)gizmo_gpu_alloc_device(cap * sizeof(DlSpliceRow), "ml_dl_s4a_srows");
    if(!g_dl_ctx.d_srows) {return false;}
    g_dl_ctx.d_srows_cap = cap;
    return true;
}

static inline bool dl_ensure_sp_buf(size_t n_cap)
{
    if(n_cap == 0u) {return true;}
    if(n_cap <= g_dl_ctx.d_sp_buf_cap && g_dl_ctx.d_sp_buf) {return true;}
    const size_t cap = std::max<size_t>(n_cap, (size_t)ML_DL_SAMPLE_CAP);
    if(!gizmo_device_has_room(cap * sizeof(int), 0.25)) {return false;}
    if(g_dl_ctx.d_sp_buf) {gizmo_gpu_free_device(g_dl_ctx.d_sp_buf); g_dl_ctx.d_sp_buf = nullptr; g_dl_ctx.d_sp_buf_cap = 0u;}
    g_dl_ctx.d_sp_buf = (int *)gizmo_gpu_alloc_device(cap * sizeof(int), "ml_dl_s4a_sp");
    if(!g_dl_ctx.d_sp_buf) {return false;}
    g_dl_ctx.d_sp_buf_cap = cap;
    return true;
}

/* Global O(N_promoted) candidate unique-key filter across MPI_COMM_WORLD:
 * Drops ONLY individual candidate rows whose (ID, ID_child_number, ID_generation) collides
 * with another candidate row (via exact hash-bucket sort). Existing particles already in b_cut
 * do not need scanning here: direct-index close checks exact keys when no rearrange occurs, and
 * rearrange/domain_decomp rebind drops/aborts any member whose key matches more than once in b_cut.
 * Returns false on allocation failure (fail-closed). */
static inline bool dl_filter_unique_global_keys(std::vector<DlSpliceRow> &rows, long long &n_dropped_out)
{
    n_dropped_out = 0;
    int n_ranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &n_ranks);

    using KeyEntry = DlUniqueKeyEntry;
    auto key_less = [](const KeyEntry &a, const KeyEntry &b) {
        if(a.id != b.id) {return a.id < b.id;}
        if(a.ch != b.ch) {return a.ch < b.ch;}
        return a.gn < b.gn;
    };
    auto key_eq = [](const KeyEntry &a, const KeyEntry &b) {
        return a.id == b.id && a.ch == b.ch && a.gn == b.gn;
    };

    int ok_loc = 1;
    std::vector<int> scnt((size_t)n_ranks, 0), sdisp((size_t)n_ranks, 0);
    std::vector<KeyEntry> sbuf;
    std::vector<uint8_t> keep;
    try {
        keep.assign(rows.size(), 1u);
        for(const auto &r : rows) {
            const int dst = (n_ranks > 1) ? (int)(dl_hash_key(r.id, r.id_child, r.id_gen) % (uint64_t)n_ranks) : 0;
            scnt[(size_t)dst]++;
        }
        int stot = 0;
        for(int rk = 0; rk < n_ranks; rk++) {sdisp[(size_t)rk] = stot; stot += scnt[(size_t)rk];}
        sbuf.resize((size_t)stot);
        std::vector<int> cur = sdisp;
        for(size_t q = 0; q < rows.size(); q++) {
            const auto &r = rows[q];
            const int dst = (n_ranks > 1) ? (int)(dl_hash_key(r.id, r.id_child, r.id_gen) % (uint64_t)n_ranks) : 0;
            sbuf[(size_t)cur[(size_t)dst]++] = {r.id, r.id_child, r.id_gen, ThisTask, (int)q};
        }
    } catch(...) {ok_loc = 0;}
    int ok_all = 0;
    MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!ok_all) {return false;}

    if(n_ranks == 1) {
        std::sort(sbuf.begin(), sbuf.end(), key_less);
        size_t s = 0;
        while(s < sbuf.size()) {
            size_t e = s + 1;
            while(e < sbuf.size() && key_eq(sbuf[s], sbuf[e])) {e++;}
            if(e - s > 1u) {
                for(size_t t = s; t < e; t++) {
                    if((size_t)sbuf[t].src_pos < keep.size()) {
                        keep[(size_t)sbuf[t].src_pos] = 0u;
                        n_dropped_out++;
                    }
                }
            }
            s = e;
        }
    } else {
        std::vector<int> rcnt((size_t)n_ranks, 0), rdisp((size_t)n_ranks, 0);
        MPI_Alltoall(scnt.data(), 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
        int rtot = 0;
        for(int rk = 0; rk < n_ranks; rk++) {rdisp[(size_t)rk] = rtot; rtot += rcnt[(size_t)rk];}
        std::vector<KeyEntry> rbuf;
        try {rbuf.resize((size_t)rtot);} catch(...) {ok_loc = 0;}
        MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!ok_all) {return false;}

        dl_alltoallv_pod(sbuf.empty() ? nullptr : sbuf.data(), scnt.data(), sdisp.data(),
                         rbuf.empty() ? nullptr : rbuf.data(), rcnt.data(), rdisp.data(),
                         sizeof(KeyEntry), MPI_COMM_WORLD);
        std::sort(rbuf.begin(), rbuf.end(), key_less);

        std::vector<int> d_scnt((size_t)n_ranks, 0), d_sdisp((size_t)n_ranks, 0);
        std::vector<std::pair<int, int>> drops;
        long long n_drop_loc = 0;
        try {
            size_t s = 0;
            while(s < rbuf.size()) {
                size_t e = s + 1;
                while(e < rbuf.size() && key_eq(rbuf[s], rbuf[e])) {e++;}
                if(e - s > 1u) {
                    for(size_t t = s; t < e; t++) {
                        if(rbuf[t].src_rank >= 0 && rbuf[t].src_rank < n_ranks) {
                            drops.emplace_back(rbuf[t].src_rank, rbuf[t].src_pos);
                            d_scnt[(size_t)rbuf[t].src_rank]++;
                            n_drop_loc++;
                        }
                    }
                }
                s = e;
            }
        } catch(...) {ok_loc = 0;}
        MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!ok_all) {return false;}

        long long n_drop_all = 0;
        MPI_Allreduce(&n_drop_loc, &n_drop_all, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        n_dropped_out = n_drop_all;
        if(n_drop_all > 0) {
            int d_stot = 0;
            for(int rk = 0; rk < n_ranks; rk++) {d_sdisp[(size_t)rk] = d_stot; d_stot += d_scnt[(size_t)rk];}
            std::vector<int> d_sbuf, d_rcnt((size_t)n_ranks, 0), d_rdisp((size_t)n_ranks, 0), d_rbuf;
            try {
                d_sbuf.resize((size_t)d_stot);
                std::vector<int> cur = d_sdisp;
                for(const auto &pr : drops) {d_sbuf[(size_t)cur[(size_t)pr.first]++] = pr.second;}
            } catch(...) {ok_loc = 0;}
            MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!ok_all) {return false;}

            MPI_Alltoall(d_scnt.data(), 1, MPI_INT, d_rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
            int d_rtot = 0;
            for(int rk = 0; rk < n_ranks; rk++) {d_rdisp[(size_t)rk] = d_rtot; d_rtot += d_rcnt[(size_t)rk];}
            try {d_rbuf.resize((size_t)d_rtot);} catch(...) {ok_loc = 0;}
            MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!ok_all) {return false;}

            MPI_Alltoallv(d_sbuf.empty() ? nullptr : d_sbuf.data(), d_scnt.data(), d_sdisp.data(), MPI_INT,
                          d_rbuf.empty() ? nullptr : d_rbuf.data(), d_rcnt.data(), d_rdisp.data(), MPI_INT, MPI_COMM_WORLD);
            for(int pos : d_rbuf) {
                if(pos >= 0 && (size_t)pos < keep.size()) {keep[(size_t)pos] = 0u;}
            }
        }
    }

    if(n_dropped_out > 0) {
        size_t w = 0;
        for(size_t q = 0; q < rows.size(); q++) {
            if(keep[q]) {
                if(w != q) {rows[w] = rows[q];}
                w++;
            }
        }
        rows.resize(w);
    }
    return true;
}

/* Rebuild dense O(1) slot_to_win_mem lookup from win_members (zeroed to -1). */
static inline void dl_rebuild_slot_map_from_members(void)
{
    g_dl_ctx.slot_to_win_mem.assign((size_t)std::max(1, NumPart), -1);
    for(size_t q = 0; q < g_dl_ctx.win_members.size(); q++) {
        const auto &m = g_dl_ctx.win_members[q];
        if(!m.aborted && !m.consumed && m.idx >= 0 && m.idx < NumPart) {
            g_dl_ctx.slot_to_win_mem[(size_t)m.idx] = (int32_t)q;
        }
    }
}

/* O(1) mid-window wake-up abort hook called in timestep.cc:process_one_wakeup_candidate
 * inside if(bin != binold), AFTER drift_particle() and BEFORE do_the_kick(). */
static inline void ml_dist_live_on_wakeup(int i)
{
    if(!g_dl_ctx.win_open || i < 0 || (size_t)i >= g_dl_ctx.slot_to_win_mem.size()) {return;}
    const int32_t q = g_dl_ctx.slot_to_win_mem[(size_t)i];
    if(q < 0 || (size_t)q >= g_dl_ctx.win_members.size()) {return;}
    DlLiveMemberPod &m = g_dl_ctx.win_members[(size_t)q];
    if((uint64_t)P[i].ID == m.id &&
       (uint64_t)P[i].ID_child_number == m.id_child &&
       (uint64_t)P[i].ID_generation == m.id_gen) {
        if(!m.aborted && !m.consumed) {
            m.aborted = 1u;
            g_dl_ctx.stat_midwin_aborts++;
        }
        g_dl_ctx.slot_to_win_mem[(size_t)i] = -1;
    }
}

/* Mark any members whose mass was zeroed by native physics (sink swallow, outflow, merge/split, wind)
 * BEFORE local rearrange or domain decomposition removes them. */
static inline void ml_dist_live_before_rearrange_or_decomp(void)
{
    if(!g_dl_ctx.win_open || g_dl_ctx.win_members.empty()) {return;}
    for(auto &m : g_dl_ctx.win_members) {
        if(m.aborted || m.consumed) {continue;}
        const int i = m.idx;
        if(i < 0 || i >= NumPart || !((double)P[i].Mass > 0.0) ||
           (uint64_t)P[i].ID != m.id || (uint64_t)P[i].ID_child_number != m.id_child ||
           (uint64_t)P[i].ID_generation != m.id_gen) {
            m.consumed = 1u;
            m.idx = -1;
            g_dl_ctx.stat_members_consumed++;
        }
    }
}

/* Rebind win_members & slot_to_win_mem after local rearrange_particle_sequence().
 * Scans only live particles in win_b_cut; if a duplicate key appeared mid-window (e.g., wind spawn),
 * aborts that individual member rather than overwriting or mis-binding. */
static inline void ml_dist_live_after_local_rearrange(void)
{
    if(!g_dl_ctx.win_open) {return;}
    if(g_dl_ctx.win_members.empty()) {
        g_dl_ctx.slot_to_win_mem.assign((size_t)std::max(1, NumPart), -1);
        return;
    }
    std::unordered_map<MlParticleKey, int32_t, DlKeyHash, DlKeyEq> kmap;
    kmap.reserve(g_dl_ctx.win_members.size() * 2u + 8u);
    std::vector<int> match_cnt(g_dl_ctx.win_members.size(), 0);
    for(size_t q = 0; q < g_dl_ctx.win_members.size(); q++) {
        auto &m = g_dl_ctx.win_members[q];
        if(m.aborted || m.consumed) {m.idx = -1; continue;}
        m.idx = -1;
        MlParticleKey key{m.id, m.id_child, m.id_gen};
        kmap[key] = (int32_t)q;
    }
    const int bc_w = g_dl_ctx.win_b_cut;
    if(bc_w >= 0 && bc_w < TIMEBINS) {
        int walked = 0;
        for(int i = FirstInTimeBin[bc_w]; i >= 0 && walked < NumPart; i = NextInTimeBin[i], walked++) {
            if(i >= NumPart || !((double)P[i].Mass > 0.0)) {continue;}
            MlParticleKey key{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number, (uint64_t)P[i].ID_generation};
            auto it = kmap.find(key);
            if(it != kmap.end()) {
                const size_t q = (size_t)it->second;
                auto &m = g_dl_ctx.win_members[q];
                match_cnt[q]++;
                if(match_cnt[q] == 1) {
                    m.idx = i;
                } else if(match_cnt[q] == 2) {
                    m.aborted = 1u;
                    m.idx = -1;
                    g_dl_ctx.stat_midwin_aborts++;
                }
            }
        }
    }
    for(size_t q = 0; q < g_dl_ctx.win_members.size(); q++) {
        auto &m = g_dl_ctx.win_members[q];
        if(!m.aborted && !m.consumed && m.idx < 0) {
            /* rearrange_particle_sequence only drops Mass <= 0 particles; record cleanly as consumed */
            m.consumed = 1u;
            g_dl_ctx.stat_members_consumed++;
        }
    }
    dl_rebuild_slot_map_from_members();
}

/* Migrate ID-keyed win_members across MPI ranks after domain_Decomposition() via O(N_promoted + NumPart)
 * hash-rendezvous MPI_Alltoallv. */
static inline void ml_dist_live_after_domain_decomp(void)
{
    if(!g_dl_ctx.win_open) {return;}
    int n_ranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &n_ranks);
    if(n_ranks == 1) {
        ml_dist_live_after_local_rearrange();
        return;
    }

    /* Step 1: Collect active (non-aborted, non-consumed) member pods to migrate via hash bucket owner. */
    struct OwnerTag { uint64_t id, ch, gn; int owner_rank, slot; };
    std::vector<int> m_scnt((size_t)n_ranks, 0), m_sdisp((size_t)n_ranks, 0);
    for(const auto &m : g_dl_ctx.win_members) {
        if(m.aborted || m.consumed) {continue;}
        const int bkt = (int)(dl_hash_key(m.id, m.id_child, m.id_gen) % (uint64_t)n_ranks);
        m_scnt[(size_t)bkt]++;
    }
    int m_stot = 0;
    for(int rk = 0; rk < n_ranks; rk++) {m_sdisp[(size_t)rk] = m_stot; m_stot += m_scnt[(size_t)rk];}
    std::vector<DlLiveMemberPod> m_sbuf((size_t)m_stot);
    {
        std::vector<int> cur = m_sdisp;
        for(const auto &m : g_dl_ctx.win_members) {
            if(m.aborted || m.consumed) {continue;}
            const int bkt = (int)(dl_hash_key(m.id, m.id_child, m.id_gen) % (uint64_t)n_ranks);
            m_sbuf[(size_t)cur[(size_t)bkt]++] = m;
        }
    }
    std::vector<int> m_rcnt((size_t)n_ranks, 0), m_rdisp((size_t)n_ranks, 0);
    MPI_Alltoall(m_scnt.data(), 1, MPI_INT, m_rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int m_rtot = 0;
    for(int rk = 0; rk < n_ranks; rk++) {m_rdisp[(size_t)rk] = m_rtot; m_rtot += m_rcnt[(size_t)rk];}
    std::vector<DlLiveMemberPod> bkt_pods((size_t)m_rtot);
    dl_alltoallv_pod(m_sbuf.empty() ? nullptr : m_sbuf.data(), m_scnt.data(), m_sdisp.data(),
                     bkt_pods.empty() ? nullptr : bkt_pods.data(), m_rcnt.data(), m_rdisp.data(),
                     sizeof(DlLiveMemberPod), MPI_COMM_WORLD);

    /* Step 2: Every rank sends (key, ThisTask, slot) for particles currently in win_b_cut
     * (walking FirstInTimeBin[win_b_cut], which domain_Decomposition/light already rebuilt). */
    std::vector<int> p_scnt((size_t)n_ranks, 0), p_sdisp((size_t)n_ranks, 0);
    const int bc_w = g_dl_ctx.win_b_cut;
    if(bc_w >= 0 && bc_w < TIMEBINS) {
        int walked = 0;
        for(int i = FirstInTimeBin[bc_w]; i >= 0 && walked < NumPart; i = NextInTimeBin[i], walked++) {
            if(i >= NumPart || !((double)P[i].Mass > 0.0)) {continue;}
            const int bkt = (int)(dl_hash_key((uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number, (uint64_t)P[i].ID_generation) % (uint64_t)n_ranks);
            p_scnt[(size_t)bkt]++;
        }
    }
    int p_stot = 0;
    for(int rk = 0; rk < n_ranks; rk++) {p_sdisp[(size_t)rk] = p_stot; p_stot += p_scnt[(size_t)rk];}
    std::vector<OwnerTag> p_sbuf((size_t)p_stot);
    if(bc_w >= 0 && bc_w < TIMEBINS) {
        std::vector<int> cur = p_sdisp;
        int walked = 0;
        for(int i = FirstInTimeBin[bc_w]; i >= 0 && walked < NumPart; i = NextInTimeBin[i], walked++) {
            if(i >= NumPart || !((double)P[i].Mass > 0.0)) {continue;}
            const uint64_t id = (uint64_t)P[i].ID, ch = (uint64_t)P[i].ID_child_number, gn = (uint64_t)P[i].ID_generation;
            const int bkt = (int)(dl_hash_key(id, ch, gn) % (uint64_t)n_ranks);
            p_sbuf[(size_t)cur[(size_t)bkt]++] = {id, ch, gn, ThisTask, i};
        }
    }
    std::vector<int> p_rcnt((size_t)n_ranks, 0), p_rdisp((size_t)n_ranks, 0);
    MPI_Alltoall(p_scnt.data(), 1, MPI_INT, p_rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int p_rtot = 0;
    for(int rk = 0; rk < n_ranks; rk++) {p_rdisp[(size_t)rk] = p_rtot; p_rtot += p_rcnt[(size_t)rk];}
    std::vector<OwnerTag> bkt_owners((size_t)p_rtot);
    dl_alltoallv_pod(p_sbuf.empty() ? nullptr : p_sbuf.data(), p_scnt.data(), p_sdisp.data(),
                     bkt_owners.empty() ? nullptr : bkt_owners.data(), p_rcnt.data(), p_rdisp.data(),
                     sizeof(OwnerTag), MPI_COMM_WORLD);

    /* Step 3: Match bucket pods against bucket owners; mark ambiguous duplicate keys as {-2, -2}
     * so we never apply a residual to the wrong particle if a duplicate key was spawned mid-window. */
    std::unordered_map<MlParticleKey, std::pair<int, int>, DlKeyHash, DlKeyEq> omap;
    omap.reserve(bkt_owners.size() * 2u + 8u);
    for(const auto &ot : bkt_owners) {
        const MlParticleKey key{ot.id, ot.ch, ot.gn};
        auto it = omap.find(key);
        if(it == omap.end()) {
            omap.emplace(key, std::make_pair(ot.owner_rank, ot.slot));
        } else {
            it->second = {-2, -2};
        }
    }
    std::vector<int> f_scnt((size_t)n_ranks, 0), f_sdisp((size_t)n_ranks, 0);
    std::vector<int> dst_rk(bkt_pods.size(), -1);
    for(size_t q = 0; q < bkt_pods.size(); q++) {
        auto &pod = bkt_pods[q];
        auto it = omap.find(MlParticleKey{pod.id, pod.id_child, pod.id_gen});
        if(it == omap.end()) {
            /* Particle was consumed (Mass <= 0) during domain_Decomposition's internal rearrange_particle_sequence(1) */
            g_dl_ctx.stat_members_consumed++;
        } else if(it->second.first < 0) {
            /* Ambiguous duplicate key appeared mid-window: cleanly abort this member */
            g_dl_ctx.stat_midwin_aborts++;
        } else {
            pod.idx = it->second.second;
            dst_rk[q] = it->second.first;
            f_scnt[(size_t)dst_rk[q]]++;
        }
    }
    int f_stot = 0;
    for(int rk = 0; rk < n_ranks; rk++) {f_sdisp[(size_t)rk] = f_stot; f_stot += f_scnt[(size_t)rk];}
    std::vector<DlLiveMemberPod> f_sbuf((size_t)f_stot);
    {
        std::vector<int> cur = f_sdisp;
        for(size_t q = 0; q < bkt_pods.size(); q++) {
            if(dst_rk[q] >= 0) {f_sbuf[(size_t)cur[(size_t)dst_rk[q]]++] = bkt_pods[q];}
        }
    }
    std::vector<int> f_rcnt((size_t)n_ranks, 0), f_rdisp((size_t)n_ranks, 0);
    MPI_Alltoall(f_scnt.data(), 1, MPI_INT, f_rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int f_rtot = 0;
    for(int rk = 0; rk < n_ranks; rk++) {f_rdisp[(size_t)rk] = f_rtot; f_rtot += f_rcnt[(size_t)rk];}
    g_dl_ctx.win_members.resize((size_t)f_rtot);
    dl_alltoallv_pod(f_sbuf.empty() ? nullptr : f_sbuf.data(), f_scnt.data(), f_sdisp.data(),
                     g_dl_ctx.win_members.empty() ? nullptr : g_dl_ctx.win_members.data(), f_rcnt.data(), f_rdisp.data(),
                     sizeof(DlLiveMemberPod), MPI_COMM_WORLD);
    dl_rebuild_slot_map_from_members();
}

/* Post-assign selective promotion vote: called unconditionally at timestep.cc AFTER BOTH
 * assigned_inplace and host paths + PM_Ti_endstep update, BEFORE process_wake_ups(). */
static inline bool ml_dist_live_post_assign_vote(int ss_mode, bool primary_open, bool cf_open,
                                                 bool drain_for_restart, int n_act, bool on_device,
                                                 double dt_displacement,
                                                 const double *d_uncov, const double *h_uncov)
{
    g_dl_ctx.just_closed_win = false;
#ifdef FORCE_EQUAL_TIMESTEPS
    (void)ss_mode; (void)primary_open; (void)cf_open; (void)drain_for_restart;
    (void)n_act; (void)on_device; (void)dt_displacement; (void)d_uncov; (void)h_uncov;
    return false;
#else
    if(ss_mode != 1 || All.NumCurrentTiStep <= 0 || All.Ti_Current >= TIMEBASE ||
       g_dl_ctx.win_open || primary_open || cf_open || drain_for_restart
#ifdef GRAVITY_DEEP_ORBIT
       || ml_deep_orbit_is_window_open()
#endif
#ifdef GRAVITY_FEWBODY_MULTIPLES
       || ml_fewbody_is_window_open()
#endif
       ) {
        return false;
    }
    const auto t0_clk = std::chrono::steady_clock::now();
    dl_init_if_needed();

    /* Global post-assign timebin histogram directly from already-updated TimeBinCount[] */
    long long loc_tb[TIMEBINS] = {0}, glob_tb[TIMEBINS] = {0};
    for(int b = 1; b < TIMEBINS; b++) {loc_tb[b] = (long long)TimeBinCount[b];}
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

    /* Decide between LIVE selective promotion vs FORWARD NATIVE SHADOW AUDIT */
    bool want_live = false;
    int  target_jmp = 1;
    if(g_dl_ctx.cur_jmp >= 1) {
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

    const int64_t ti_snap_cap = (All.Ti_nextoutput > All.Ti_Current && All.Ti_nextoutput < TIMEBASE)
                              ? (int64_t)All.Ti_nextoutput : (int64_t)TIMEBASE;
    int64_t ti_hard_cap = ti_snap_cap;
#ifdef PMGRID
    if(All.PM_Ti_endstep > All.Ti_Current && (int64_t)All.PM_Ti_endstep < ti_hard_cap) {
        ti_hard_cap = (int64_t)All.PM_Ti_endstep;
    }
#endif
    struct DlPickCand { int bc = -1; bool is_p1 = false; double score = -1.0; };
    auto pick_best_bcut_for_jmp = [&](int j, bool req_cert, bool for_shadow) -> DlPickCand {
        DlPickCand out{};
        if(req_cert && !g_dl_ctx.jmps[j - 1].certified) {return out;}
        long long best_deep_nom = 0;
        const int bc_hi_lim = std::min(b_max_occ, TIMEBINS - 2);
        for(int bc = b_min_occ + 1; bc <= bc_hi_lim; bc++) {
            if(!TimeBinActive[bc]) {continue;}
            const int b_lo_cand = bc - j;
            /* Strict depth-j guarantee: bin (bc - j) MUST be occupied so j-level jumps are
             * genuinely present in both shadow audits and live promotions (never shallow-only!). */
            if(b_lo_cand < 1 || glob_tb[b_lo_cand] <= 0) {continue;}
            /* Active-bin synchrony invariant: EVERY occupied bin in [b_lo_cand, bc-1] MUST be active now! */
            bool sync_ok = true;
            long long nom = 0;
            double work_saved = 0.0;
            for(int b = b_lo_cand; b < bc; b++) {
                if(glob_tb[b] > 0) {
                    if(!TimeBinActive[b]) {sync_ok = false; break;}
                    nom += glob_tb[b];
                    work_saved += (double)glob_tb[b] * (double)((1LL << (bc - b)) - 1LL);
                }
            }
            if(!sync_ok || nom < 1LL) {continue;}
            const int64_t dti = (int64_t)GET_INTEGERTIME_FROM_TIMEBIN(bc);
            if(dti <= 0 || (ti_now % dti) != 0 || ti_now + dti > ti_hard_cap) {continue;}
            const double dt_code = (double)dti * All.Timebase_interval;
            if(All.MaxSizeTimestep > 0.0 && dt_code > All.MaxSizeTimestep * (1.0 + 1.0e-9)) {continue;}
            if(dt_displacement > 0.0 && dt_code > dt_displacement * (1.0 + 1.0e-9)) {continue;}
            /* Skip a recently-vetoed empty bc independently per bin for 4*dti in both shadow and live modes. */
            if(g_dl_ctx.last_empty_ti[bc] >= 0 && ti_now >= g_dl_ctx.last_empty_ti[bc] &&
               (ti_now - g_dl_ctx.last_empty_ti[bc]) < 4LL * dti) {continue;}
            if(for_shadow) {
                /* Shadow audits prefer the SMALLEST legal bc whose exact depth-j bin has
                 * >= ML_DL_MIN_CERT_N samples (fast turnaround + true depth-j certification). */
                const long long deep_n = glob_tb[b_lo_cand];
                if(deep_n >= (long long)ML_DL_MIN_CERT_N) {out.bc = bc; out.is_p1 = true; out.score = (double)deep_n; return out;}
                if(deep_n > best_deep_nom) {best_deep_nom = deep_n; out.bc = bc; out.score = (double)deep_n;}
            } else {
                /* Priority 1: Directly promote b_min_occ upward by the full certified j bins
                 * (removes the finest sync points when every band member is eligible, with minimum window duration). */
                if(b_lo_cand == b_min_occ) {out.bc = bc; out.is_p1 = true; out.score = work_saved; return out;}
                /* Priority 2: Maximize skipped particle-steps per fine sync point locked
                 * (prevents long coarse-bin windows from locking out fine syncs!). */
                const int lock_shift = std::min(30, std::max(0, bc - b_min_occ));
                const double work_rate = work_saved / (double)(1LL << lock_shift);
                if(work_rate > out.score) {out.bc = bc; out.is_p1 = false; out.score = work_rate;}
            }
        }
        return out;
    };

    auto pick_best_live_across_jmps = [&](int max_j, int &out_j, int &out_bc) {
        out_j = 0; out_bc = -1;
        double best_p2_score = -1.0;
        int best_p2_j = 0, best_p2_bc = -1;
        for(int j = max_j; j >= 1; j--) {
            const DlPickCand c = pick_best_bcut_for_jmp(j, true, false);
            if(c.bc <= b_min_occ) {continue;}
            if(c.is_p1) {out_j = j; out_bc = c.bc; return;}
            if(c.score > best_p2_score) {best_p2_score = c.score; best_p2_j = j; best_p2_bc = c.bc;}
        }
        if(best_p2_j > 0) {out_j = best_p2_j; out_bc = best_p2_bc;}
    };

    int chosen_jmp = 0, b_cut = -1;
    const bool was_audit_or_climb = (!want_live && g_dl_ctx.cur_jmp >= 1);
    if(want_live) {
        pick_best_live_across_jmps(target_jmp, chosen_jmp, b_cut);
    } else {
        const DlPickCand c = pick_best_bcut_for_jmp(target_jmp, false, true);
        if(c.bc > b_min_occ) {chosen_jmp = target_jmp; b_cut = c.bc;}
    }
    if(chosen_jmp <= 0 && was_audit_or_climb) {
        want_live = true;
        pick_best_live_across_jmps(g_dl_ctx.cur_jmp, chosen_jmp, b_cut);
    }
    if(chosen_jmp <= 0 || b_cut <= b_min_occ) {return false;}
    const int b_lo_band = std::max(1, b_cut - chosen_jmp);

    const int64_t dti_cut = (int64_t)GET_INTEGERTIME_FROM_TIMEBIN(b_cut);
    const int64_t ti_end  = ti_now + dti_cut;
    const double df_w = (All.ComovingIntegrationOn != 0)
                      ? (double)get_drift_factor_undilated((integertime)ti_now, (integertime)ti_end)
                      : ((double)dti_cut * All.Timebase_interval);
    const double gk_w = (All.ComovingIntegrationOn != 0)
                      ? (double)get_gravkick_factor((integertime)ti_now, (integertime)ti_end, -1, 0)
                      : ((double)dti_cut * All.Timebase_interval);
    const double dt_phys = (All.ComovingIntegrationOn != 0 && All.cf_hubble_a > 0.0)
                         ? (((double)dti_cut * All.Timebase_interval) / (double)All.cf_hubble_a)
                         : ((double)dti_cut * All.Timebase_interval);
    if(!(df_w > 0.0) || !(dt_phys > 0.0) || !std::isfinite(df_w) || !std::isfinite(gk_w)) {return false;}

    /* Check fail-closed headroom array availability across ALL ranks! */
    const int n_act_eff = std::min(std::max(0, n_act), (int)ActiveParticleList.size());
    const bool use_dev_u = on_device && dl_use_gpu() && (d_uncov != nullptr);
    const bool have_u_loc = (n_act_eff == 0) || use_dev_u || (h_uncov != nullptr);
    int u_ok_l = have_u_loc ? 1 : 0, u_ok_all = 0;
    MPI_Allreduce(&u_ok_l, &u_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!u_ok_all) {return false;}

    /* Per-particle selective eligibility pass: eligible iff b_i < b_cut, !Tier-B, AND
     * get_physical_timestep_from_timebin(b_cut, i, P) <= dt_uncovered_min[k]! */
    const int b_targ_hi = std::max(b_min_occ, b_max_occ - 2);
    const double sfr_to_code = (double)(UNIT_TIME_IN_YR / UNIT_MASS_IN_SOLAR);
    long long loc_stats[4] = {0, 0, 0, 0}; /* [n_elig, n_tot_lt_bcut, n_elig_btarg, n_tot_btarg] */
    double loc_mom[3] = {0.0, 0.0, 0.0};
    std::vector<DlSpliceRow> prom_rows;
    std::vector<int> shadow_elig_idx;
    int prep_ok_loc = 1;

    /* O(TIMEBINS) rank-local band count: ranks with ZERO particles in [b_lo_band, b_cut-1]
     * skip ALL GPU H2D copies, kernels, and fences! */
    long long n_band_loc = 0;
    for(int b = b_lo_band; b < b_cut; b++) {n_band_loc += (long long)TimeBinCount[b];}

    if(n_band_loc > 0 && use_dev_u && n_act_eff > 0) {
        if(!dl_ensure_act_bufs(n_act_eff)) {
            prep_ok_loc = 0;
        } else {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            const Kokkos::DefaultExecutionSpace ex{};
            Kokkos::deep_copy(ex,
                Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.d_act_buf, (size_t)n_act_eff),
                Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(ActiveParticleList.data(), (size_t)n_act_eff));
            const int *da = g_dl_ctx.d_act_buf;
            int *d_flag   = g_dl_ctx.d_nb_buf;
            const double *du = d_uncov;
            const struct particle_data *kp = P;
            const struct gas_cell_data *kc = CellP;
            const int n_p = NumPart, n_g = N_gas;
            const int bc_cur = b_cut;
            const int bl_cur = b_lo_band;
            const int bt_hi  = b_targ_hi;
            long long n_deep_loc = 0;
            Kokkos::parallel_reduce("ml_dl_s4a_elig_gpu", Kokkos::RangePolicy<>(ex, 0, n_act_eff),
                KOKKOS_LAMBDA(const int k, long long &nel, long long &nlt, long long &nebt, long long &ntbt,
                              long long &ndeep, double &sv2, double &sh, double &scnt) {
                    const int i = da[k];
                    d_flag[k] = 0;
                    if(i < 0 || i >= n_p) {return;}
                    const int b = (int)kp[i].TimeBin;
                    if(b < bl_cur || b >= bc_cur) {return;}
                    nlt++;
                    const bool in_bt = (b <= bt_hi);
                    if(in_bt) {ntbt++;}
                    const double dt_bc = get_physical_timestep_from_timebin(bc_cur, i, const_cast<struct particle_data *>(kp));
                    if(!(dt_bc > 0.0) || !isfinite(du[k]) || !(dt_bc <= du[k])) {return;}
                    if(dl_particle_has_tierb_event_dev(i, n_p, n_g, dt_bc, sfr_to_code, kp, kc)) {return;}
                    const bool is_deep = (b == bl_cur);
                    d_flag[k] = is_deep ? 2 : 1;
                    nel++;
                    if(is_deep) {ndeep++;}
                    if(in_bt) {nebt++;}
                    const double vx = (double)kp[i].Vel[0], vy = (double)kp[i].Vel[1], vz = (double)kp[i].Vel[2];
                    const double hi = (double)ForceSoftening_KernelRadius_P(i, kp);
                    sv2  += vx*vx + vy*vy + vz*vz;
                    sh   += (hi > 1.0e-12) ? hi : 1.0e-12;
                    scnt += 1.0;
                }, Kokkos::Sum<long long>(loc_stats[0]), Kokkos::Sum<long long>(loc_stats[1]),
                   Kokkos::Sum<long long>(loc_stats[2]), Kokkos::Sum<long long>(loc_stats[3]),
                   Kokkos::Sum<long long>(n_deep_loc),
                   Kokkos::Sum<double>(loc_mom[0]), Kokkos::Sum<double>(loc_mom[1]), Kokkos::Sum<double>(loc_mom[2]));

            const int n_el = (int)loc_stats[0];
            if(n_el > 0) {
                if(want_live) {
                    if(!dl_ensure_srows((size_t)n_el)) {
                        prep_ok_loc = 0;
                    } else {
                        DlSpliceRow *d_rows = g_dl_ctx.d_srows;
                        int n_comp = 0;
                        Kokkos::parallel_scan("ml_dl_s4a_pack_gpu", Kokkos::RangePolicy<>(ex, 0, n_act_eff),
                            KOKKOS_LAMBDA(const int k, int &upd, const bool final_pass) {
                                const int fl = (d_flag[k] != 0) ? 1 : 0;
                                if(final_pass && fl != 0) {
                                    const int i = da[k];
                                    DlSpliceRow r{};
                                    r.id = (uint64_t)kp[i].ID;
                                    r.id_child = (uint64_t)kp[i].ID_child_number;
                                    r.id_gen = (uint64_t)kp[i].ID_generation;
                                    r.idx = i;
                                    r.binold = (int)kp[i].TimeBin;
                                    r.ptype = (int)kp[i].Type;
                                    r.mass = (double)kp[i].Mass;
                                    r.sfr = 0.0; r.sink_mass = 0.0; r.sink_mdot = 0.0;
#ifdef GALSF
                                    if(kp[i].Type == 0 && i < n_g) {r.sfr = (double)kc[i].Sfr;}
#endif
#ifdef SINK_PARTICLES
                                    if(kp[i].Type == 5) {r.sink_mass = (double)kp[i].Sink_Mass; r.sink_mdot = (double)kp[i].Sink_Mdot;}
#endif
                                    d_rows[upd] = r;
                                }
                                upd += fl;
                            }, n_comp);
                        try {
                            prom_rows.resize((size_t)n_comp);
                            Kokkos::deep_copy(ex,
                                Kokkos::View<DlSpliceRow*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(prom_rows.data(), (size_t)n_comp),
                                Kokkos::View<const DlSpliceRow*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_rows, (size_t)n_comp));
                            ex.fence("ml_dl_s4a_pack_d2h");
                        } catch(...) {prep_ok_loc = 0; prom_rows.clear();}
                    }
                } else {
                    /* Sample exact depth-j bin (d_flag==2) first up to ML_DL_SAMPLE_CAP using
                     * the persistent d_sp_buf buffer, then fill remaining slots from shallower bins. */
                    const int n_deep = (int)n_deep_loc;
                    const int n_shal = n_el - n_deep;
                    if(dl_ensure_sp_buf((size_t)ML_DL_SAMPLE_CAP)) {
                        int *d_sp = g_dl_ctx.d_sp_buf;
                        int n_got_d = 0;
                        if(n_deep > 0) {
                            const int st_d = std::max(1, (n_deep + ML_DL_SAMPLE_CAP - 1) / ML_DL_SAMPLE_CAP);
                            const int ro_d = (st_d > 1) ? (int)((uint64_t)(ti_now ^ ((int64_t)ThisTask * 2654435761LL)) % (uint64_t)st_d) : 0;
                            int n_sd = 0;
                            Kokkos::parallel_scan("ml_dl_s4a_sh_scan_deep", Kokkos::RangePolicy<>(ex, 0, n_act_eff),
                                KOKKOS_LAMBDA(const int k, int &upd, const bool final_pass) {
                                    const int fl = (d_flag[k] == 2) ? 1 : 0;
                                    if(final_pass && fl != 0 && ((upd % st_d) == ro_d)) {
                                        const int pos = upd / st_d;
                                        if(pos < ML_DL_SAMPLE_CAP) {d_sp[pos] = da[k];}
                                    }
                                    upd += fl;
                                }, n_sd);
                            n_got_d = std::min(ML_DL_SAMPLE_CAP, (n_sd > ro_d) ? (1 + (n_sd - 1 - ro_d) / st_d) : 0);
                        }
                        int n_got_s = 0;
                        const int rem_cap = ML_DL_SAMPLE_CAP - n_got_d;
                        if(n_shal > 0 && rem_cap > 0) {
                            const int st_s = std::max(1, (n_shal + rem_cap - 1) / rem_cap);
                            const int ro_s = (st_s > 1) ? (int)((uint64_t)(ti_now ^ ((int64_t)ThisTask * 2654435761LL)) % (uint64_t)st_s) : 0;
                            int n_ss = 0;
                            Kokkos::parallel_scan("ml_dl_s4a_sh_scan_shal", Kokkos::RangePolicy<>(ex, 0, n_act_eff),
                                KOKKOS_LAMBDA(const int k, int &upd, const bool final_pass) {
                                    const int fl = (d_flag[k] == 1) ? 1 : 0;
                                    if(final_pass && fl != 0 && ((upd % st_s) == ro_s)) {
                                        const int pos = upd / st_s;
                                        if(pos < rem_cap) {d_sp[n_got_d + pos] = da[k];}
                                    }
                                    upd += fl;
                                }, n_ss);
                            n_got_s = std::min(rem_cap, (n_ss > ro_s) ? (1 + (n_ss - 1 - ro_s) / st_s) : 0);
                        }
                        const int n_got = n_got_d + n_got_s;
                        if(n_got > 0) {
                            try {
                                shadow_elig_idx.resize((size_t)n_got);
                                Kokkos::deep_copy(ex,
                                    Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(shadow_elig_idx.data(), (size_t)n_got),
                                    Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_sp, (size_t)n_got));
                                ex.fence("ml_dl_s4a_sh_d2h");
                            } catch(...) {shadow_elig_idx.clear();}
                        }
                    }
                }
            }
        }
    } else if(n_band_loc > 0 && n_act_eff > 0) {
        std::vector<int> shadow_deep_idx, shadow_shal_idx;
        try {
            for(int k = 0; k < n_act_eff; k++) {
                const int i = ActiveParticleList[(size_t)k];
                if(i < 0 || i >= NumPart) {continue;}
                const int b = (int)P[i].TimeBin;
                if(b < b_lo_band || b >= b_cut) {continue;}
                loc_stats[1]++;
                const bool in_bt = (b <= b_targ_hi);
                if(in_bt) {loc_stats[3]++;}
                const double dt_bc = get_physical_timestep_from_timebin(b_cut, i, P);
                if(!(dt_bc > 0.0) || !std::isfinite(h_uncov[k]) || !(dt_bc <= h_uncov[k])) {continue;}
                if(dl_particle_has_tierb_event_dev(i, NumPart, N_gas, dt_bc, sfr_to_code, P, CellP)) {continue;}
#ifdef GRAVITY_DEEP_ORBIT
                if(ml_deep_orbit_is_inflight_member(i)) {continue;}
#endif
#ifdef GRAVITY_FEWBODY_MULTIPLES
                if(ml_fewbody_is_inflight_member(i)) {continue;}
#endif
                loc_stats[0]++;
                if(in_bt) {loc_stats[2]++;}
                const double vx = (double)P[i].Vel[0], vy = (double)P[i].Vel[1], vz = (double)P[i].Vel[2];
                const double hi = std::max(1.0e-12, (double)ForceSoftening_KernelRadius(i));
                loc_mom[0] += vx*vx + vy*vy + vz*vz;
                loc_mom[1] += hi;
                loc_mom[2] += 1.0;
                if(want_live) {
                    DlSpliceRow r{};
                    r.id = (uint64_t)P[i].ID; r.id_child = (uint64_t)P[i].ID_child_number; r.id_gen = (uint64_t)P[i].ID_generation;
                    r.idx = i; r.binold = b; r.ptype = (int)P[i].Type; r.mass = (double)P[i].Mass;
                    r.sfr = 0.0; r.sink_mass = 0.0; r.sink_mdot = 0.0;
#ifdef GALSF
                    if(P[i].Type == 0 && i < N_gas) {r.sfr = (double)CellP[i].Sfr;}
#endif
#ifdef SINK_PARTICLES
                    if(P[i].Type == 5) {r.sink_mass = (double)P[i].Sink_Mass; r.sink_mdot = (double)P[i].Sink_Mdot;}
#endif
                    prom_rows.push_back(r);
                } else if(b == b_lo_band) {
                    shadow_deep_idx.push_back(i);
                } else {
                    shadow_shal_idx.push_back(i);
                }
            }
            if(!want_live) {
                const int n_d = (int)shadow_deep_idx.size();
                if(n_d <= ML_DL_SAMPLE_CAP) {
                    shadow_elig_idx.insert(shadow_elig_idx.end(), shadow_deep_idx.begin(), shadow_deep_idx.end());
                } else {
                    for(int q = 0; q < ML_DL_SAMPLE_CAP; q++) {
                        shadow_elig_idx.push_back(shadow_deep_idx[(size_t)((int64_t)q * (int64_t)n_d / (int64_t)ML_DL_SAMPLE_CAP)]);
                    }
                }
                const int rem = ML_DL_SAMPLE_CAP - (int)shadow_elig_idx.size();
                const int n_s = (int)shadow_shal_idx.size();
                if(rem > 0 && n_s > 0) {
                    if(n_s <= rem) {
                        shadow_elig_idx.insert(shadow_elig_idx.end(), shadow_shal_idx.begin(), shadow_shal_idx.end());
                    } else {
                        for(int q = 0; q < rem; q++) {
                            shadow_elig_idx.push_back(shadow_shal_idx[(size_t)((int64_t)q * (int64_t)n_s / (int64_t)rem)]);
                        }
                    }
                }
            }
        } catch(...) {prep_ok_loc = 0; prom_rows.clear(); shadow_elig_idx.clear();}
    }

    /* Single fused MPI_Allreduce for stats, moments, and prep_ok (instead of 3 separate collectives!). */
    double loc_pack[8] = {
        (double)loc_stats[0], (double)loc_stats[1], (double)loc_stats[2], (double)loc_stats[3],
        loc_mom[0], loc_mom[1], loc_mom[2], prep_ok_loc ? 0.0 : 1.0
    };
    double glob_pack[8] = {0.0};
    MPI_Allreduce(loc_pack, glob_pack, 8, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    const long long glob_stats[4] = {
        (long long)llround(glob_pack[0]), (long long)llround(glob_pack[1]),
        (long long)llround(glob_pack[2]), (long long)llround(glob_pack[3])
    };
    const double glob_mom[3] = {glob_pack[4], glob_pack[5], glob_pack[6]};
    const bool prep_ok_all   = (glob_pack[7] < 0.5);

    if(!prep_ok_all || glob_stats[0] < 1LL || !(glob_mom[2] >= 1.0)) {
        if(glob_stats[1] > 0 && glob_stats[0] == 0) {
            g_dl_ctx.stat_tierb_vetoes++;
            g_dl_ctx.last_empty_ti[b_cut] = ti_now;
        }
        g_dl_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
        return false;
    }

    const double v_sc = std::max(1.0e-6, sqrt(glob_mom[0] / glob_mom[2]));
    const double r_sc = std::max(1.0e-12, glob_mom[1] / glob_mom[2]);

    if(!want_live) {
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
            sh.elig_indices.swap(shadow_elig_idx);
            sh.samples.clear();
            g_dl_ctx.jmps[chosen_jmp - 1].wins_since_audit = 0;
            g_dl_ctx.tot_wins_since_climb = 0;
            if(chosen_jmp > g_dl_ctx.cur_jmp) {g_dl_ctx.probe_cooldown = 4;}
        }
        g_dl_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
        return false;
    }

    /* Global O(N_promoted) candidate unique-key filter BEFORE any mutation: skip when <=1 global
     * candidate (cannot collide with itself); otherwise drop ONLY individual colliding keys. */
    long long n_dup_dropped = 0;
    long long glob_prom_n   = glob_stats[0];
    long long glob_btarg_el = glob_stats[2];
    if(glob_prom_n > 1LL) {
        if(!dl_filter_unique_global_keys(prom_rows, n_dup_dropped)) {
            g_dl_ctx.stat_dup_key_vetoes++;
            g_dl_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
            return false;
        }
        if(n_dup_dropped > 0) {
            g_dl_ctx.stat_dup_key_vetoes += n_dup_dropped;
            long long loc_kept[2] = {(long long)prom_rows.size(), 0};
            for(const auto &r : prom_rows) {if(r.binold <= b_targ_hi) {loc_kept[1]++;}}
            long long glob_kept[2] = {0, 0};
            MPI_Allreduce(loc_kept, glob_kept, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            glob_prom_n   = glob_kept[0];
            glob_btarg_el = glob_kept[1];
            if(glob_prom_n < 1LL) {
                g_dl_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
                return false;
            }
        }
    }

    /* Pre-acquire ML residual params BEFORE splicing TimeBin if this jmp requires ML residual
     * (guarantees zero fallback to uncertified classical base after TimeBin mutation!). */
    const bool req_ml_res = (chosen_jmp >= 1 && chosen_jmp <= ML_DL_MAX_JMP &&
                             g_dl_ctx.jmps[chosen_jmp - 1].use_ml_res);
    std::vector<double> pre_h_par;
    int ml_ready_loc = 1;
    if(req_ml_res) {
        ml_ready_loc = 0;
        if(g_dl_ctx.op_kin_id >= 0) {
            const int eng_slot = std::min(chosen_jmp - 1, ML_DL_OP_SLOTS - 1);
            MlModelLease lease{};
            if(ml_engine_acquire_lease(g_dl_ctx.op_kin_id, eng_slot, 0ULL, lease, /*host_sync_only=*/true)) {
                pre_h_par.assign(lease.arch.n_params, 0.0);
                if(ml_engine_copy_leased_params_host(lease, pre_h_par.data(), lease.arch.n_params) && !pre_h_par.empty()) {
                    ml_ready_loc = 1;
                }
                (void)ml_engine_release_lease_raw(lease, nullptr);
            }
        }
    }

    /* Collective memory allocation, ML lease readiness, & device headroom check BEFORE mutating TimeBin or P[]! */
    const bool use_gpu_set = dl_use_gpu();
    int mem_ok_loc = ml_ready_loc;
    std::vector<DlLiveMemberPod> new_members;
    std::vector<int> h_pidx;
    if(mem_ok_loc) {
        try {
            if(g_dl_ctx.slot_to_win_mem.size() < (size_t)std::max(1, NumPart)) {
                g_dl_ctx.slot_to_win_mem.assign((size_t)std::max(1, NumPart), -1);
            }
            new_members.resize(prom_rows.size());
            if(use_gpu_set && !prom_rows.empty()) {h_pidx.resize(prom_rows.size());}
            for(size_t q = 0; q < prom_rows.size(); q++) {
                const auto &r = prom_rows[q];
                DlLiveMemberPod m{};
                m.id = r.id; m.id_child = r.id_child; m.id_gen = r.id_gen;
                m.idx = r.idx; m.mass = r.mass; m.is_gas = (r.ptype == 0) ? 1u : 0u;
                new_members[q] = m;
                if(use_gpu_set) {h_pidx[q] = r.idx;}
            }
            if(use_gpu_set && !prom_rows.empty()) {
                if(!dl_ensure_mem_pods(new_members.size()) || !dl_ensure_act_bufs((int)prom_rows.size())) {
                    mem_ok_loc = 0;
                }
            }
            if(mem_ok_loc && req_ml_res && use_gpu_set) {
                if(pre_h_par.size() > g_dl_ctx.d_mlp_params_cap || !g_dl_ctx.d_mlp_params) {
                    if(g_dl_ctx.d_mlp_params) {gizmo_gpu_free_device(g_dl_ctx.d_mlp_params);}
                    g_dl_ctx.d_mlp_params = (double *)gizmo_gpu_alloc_device(pre_h_par.size() * sizeof(double), "ml_dl_par");
                    g_dl_ctx.d_mlp_params_cap = g_dl_ctx.d_mlp_params ? pre_h_par.size() : 0u;
                }
                if(!g_dl_ctx.d_mlp_params) {mem_ok_loc = 0;}
            }
        } catch(...) {mem_ok_loc = 0;}
    }
    int mem_ok_all = 0;
    MPI_Allreduce(&mem_ok_loc, &mem_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!mem_ok_all) {
        g_dl_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
        return false;
    }

    /* Selective Splice O(N_promoted): move ONLY admitted particles from binold -> b_cut! */
    const int n_prom = (int)prom_rows.size();
    for(int q = 0; q < n_prom; q++) {
        const auto &r = prom_rows[(size_t)q];
        const int i = r.idx;
        const int binold = r.binold;
        if(binold != b_cut) {
            TimeBinCount[binold]--;
            if(r.ptype == 0) {
                TimeBinCountGas[binold]--;
#ifdef GALSF
                TimeBinSfr[binold] -= r.sfr;
                TimeBinSfr[b_cut]  += r.sfr;
#endif
            }
#ifdef SINK_PARTICLES
            if(r.ptype == 5) {
                TimeBin_Sink_mass[binold]          -= r.sink_mass;
                TimeBin_Sink_dynamicalmass[binold] -= r.mass;
                TimeBin_Sink_Mdot[binold]          -= r.sink_mdot;
                if(r.sink_mass > 0.0) {TimeBin_Sink_Medd[binold] -= r.sink_mdot / r.sink_mass;}
                TimeBin_Sink_mass[b_cut]           += r.sink_mass;
                TimeBin_Sink_dynamicalmass[b_cut]  += r.mass;
                TimeBin_Sink_Mdot[b_cut]           += r.sink_mdot;
                if(r.sink_mass > 0.0) {TimeBin_Sink_Medd[b_cut]  += r.sink_mdot / r.sink_mass;}
            }
#endif
            const int prev = PrevInTimeBin[i];
            const int next = NextInTimeBin[i];
            if(FirstInTimeBin[binold] == i) {FirstInTimeBin[binold] = next;}
            if(LastInTimeBin[binold]  == i) {LastInTimeBin[binold]  = prev;}
            if(prev >= 0) {NextInTimeBin[prev] = next;}
            if(next >= 0) {PrevInTimeBin[next] = prev;}

            if(TimeBinCount[b_cut] > 0) {
                PrevInTimeBin[i] = LastInTimeBin[b_cut];
                NextInTimeBin[LastInTimeBin[b_cut]] = i;
                NextInTimeBin[i] = -1;
                LastInTimeBin[b_cut] = i;
            } else {
                FirstInTimeBin[b_cut] = LastInTimeBin[b_cut] = i;
                PrevInTimeBin[i] = NextInTimeBin[i] = -1;
            }
            TimeBinCount[b_cut]++;
            if(r.ptype == 0) {TimeBinCountGas[b_cut]++;}
        }
        g_dl_ctx.slot_to_win_mem[(size_t)i] = (int32_t)q;
    }

    /* Update P[i].TimeBin = b_cut & P[i].dt_step = dti_cut on GPU (preallocated above!) or Host */
    if(n_prom > 0) {
        if(use_gpu_set) {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            const Kokkos::DefaultExecutionSpace ex{};
            Kokkos::deep_copy(ex,
                Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.d_act_buf, (size_t)n_prom),
                Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_pidx.data(), (size_t)n_prom));
            const int *dp = g_dl_ctx.d_act_buf;
            struct particle_data *kp = P;
            const int bc_set = b_cut;
            const integertime dti_set = (integertime)dti_cut;
            Kokkos::parallel_for("ml_dl_s4a_set_bin_gpu", Kokkos::RangePolicy<>(ex, 0, n_prom),
                KOKKOS_LAMBDA(const int q) {
                    const int i = dp[q];
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
                    if(kp[i].Type == 5) {
                        const double dt_old_p = get_physical_timestep_from_timebin((int)kp[i].TimeBin, i, kp);
                        const double dt_new_p = get_physical_timestep_from_timebin(bc_set, i, kp);
                        kp[i].dt_since_last_gas_search += (dt_new_p - dt_old_p);
                        if(All.Ti_Current != 0 &&
                           kp[i].dt_since_last_gas_search > 0.49 * get_physical_timestep_from_timebin(kp[i].Sink_TimeBinGasNeighbor, i, kp)) {
                            kp[i].do_gas_search_this_timestep = 1;
                        }
                    }
#endif
                    kp[i].TimeBin = bc_set;
                    kp[i].dt_step = dti_set;
                });
            ex.fence("ml_dl_s4a_set_bin_done");
        } else {
            for(int q = 0; q < n_prom; q++) {
                const int i = prom_rows[(size_t)q].idx;
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
                if(P[i].Type == 5) {
                    const double dt_old_p = get_physical_timestep_from_timebin((int)P[i].TimeBin, i, P);
                    const double dt_new_p = get_physical_timestep_from_timebin(b_cut, i, P);
                    P[i].dt_since_last_gas_search += (dt_new_p - dt_old_p);
                    if(All.Ti_Current != 0 &&
                       P[i].dt_since_last_gas_search > 0.49 * get_physical_timestep_from_timebin(P[i].Sink_TimeBinGasNeighbor, i, P)) {
                        P[i].do_gas_search_this_timestep = 1;
                    }
                }
#endif
                P[i].TimeBin = b_cut;
                P[i].dt_step = (integertime)dti_cut;
            }
            gpu_particles_arena_invalidate();
        }
    }

    /* Update LowestOccupiedTimeBinGlobal & record exact sync points fully eliminated */
    int loc_lo = TIMEBINS - 1;
    for(int b = 1; b < TIMEBINS; b++) {if(TimeBinCount[b] > 0) {loc_lo = b; break;}}
    int glob_lo_after = TIMEBINS - 1;
    MPI_Allreduce(&loc_lo, &glob_lo_after, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(glob_lo_after < TIMEBINS) {LowestOccupiedTimeBinGlobal = glob_lo_after;}
    if(glob_lo_after > b_min_occ) {
        const int eff_j = std::min(chosen_jmp, glob_lo_after - b_min_occ);
        g_dl_ctx.stat_syncs_removed += (1LL << eff_j) - 1LL;
    }

    g_dl_ctx.win_members.swap(new_members);
    g_dl_ctx.win_h_par.swap(pre_h_par);
    g_dl_ctx.win_open       = true;
    g_dl_ctx.win_armed      = false;
    g_dl_ctx.win_used_ml    = false;
    g_dl_ctx.win_ml_ready   = req_ml_res;
    g_dl_ctx.win_jmp        = chosen_jmp;
    g_dl_ctx.win_b_cut      = b_cut;
    g_dl_ctx.win_ti_beg     = ti_now;
    g_dl_ctx.win_ti_end     = ti_end;
    g_dl_ctx.win_df_w       = df_w;
    g_dl_ctx.win_gk_w       = gk_w;
    g_dl_ctx.win_dt_phys    = dt_phys;
    g_dl_ctx.win_v_scale    = v_sc;
    g_dl_ctx.win_r_scale    = r_sc;
    g_dl_ctx.win_glob_omega = glob_prom_n;
    g_dl_ctx.stat_f_adm_sync_num += glob_btarg_el;
    g_dl_ctx.stat_f_adm_sync_den += glob_stats[3];
    g_dl_ctx.stat_act_before_tot += glob_stats[1];
    g_dl_ctx.stat_act_after_tot  += (glob_stats[1] - glob_prom_n);
    g_dl_ctx.jmps[chosen_jmp - 1].wins_since_audit++;
    g_dl_ctx.tot_wins_since_climb++;
    if(g_dl_ctx.probe_cooldown > 0) {g_dl_ctx.probe_cooldown--;}

    g_dl_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
    return true;
#endif
}

/* Opening-kick hook: called right after do_first_halfstep_kick().
 * Never overrides P[p].Vel (or ParticleVel / P.dp) at t_0; stores optional (dx_res, dv_res)
 * into win_members[] when use_ml is active and applies them cleanly at t_1 close. */
static inline void ml_dist_live_arm_drift_after_opening_kick(int ss_mode, bool primary_window_active)
{
    if(ss_mode != 1 || !g_dl_ctx.inited) {return;}
    const auto t0_clk = std::chrono::steady_clock::now();
    const int64_t ti_now = (int64_t)All.Ti_Current;
    const bool use_gpu = dl_use_gpu();

    /* Branch A: live selective-promotion window arming right after do_first_halfstep_kick() */
    if(g_dl_ctx.win_open && !g_dl_ctx.win_armed && ti_now == g_dl_ctx.win_ti_beg) {
        g_dl_ctx.win_armed = true;
        const int n_mem = (int)g_dl_ctx.win_members.size();
        const std::vector<double> &h_par = g_dl_ctx.win_h_par;
        const bool use_ml = g_dl_ctx.win_ml_ready && !h_par.empty();

        if(use_ml) {
            if(use_gpu && n_mem > 0) {
                const Kokkos::DefaultExecutionSpace ex{};
                Kokkos::deep_copy(ex,
                    Kokkos::View<double*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.d_mlp_params, h_par.size()),
                    Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_par.data(), h_par.size()));
            }
            g_dl_ctx.stat_ml_res_wins++;
        }

        g_dl_ctx.win_used_ml = use_ml;
        if(use_ml && n_mem > 0) {
            const double gk_w = g_dl_ctx.win_gk_w, dt_p = g_dl_ctx.win_dt_phys;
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

            if(use_gpu) {
                GIZMO_GPU_ENSURE_ALL_FRESH();
                const Kokkos::DefaultExecutionSpace ex{};
                Kokkos::deep_copy(ex,
                    Kokkos::View<DlLiveMemberPod*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.d_mem_pods, (size_t)n_mem),
                    Kokkos::View<const DlLiveMemberPod*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.win_members.data(), (size_t)n_mem));
                const double *dpar = g_dl_ctx.d_mlp_params;
                DlLiveMemberPod *dpods = g_dl_ctx.d_mem_pods;
                const struct particle_data *kp = P;
                const struct gas_cell_data *kc = CellP;
                const int n_p = NumPart, n_g = N_gas;
                Kokkos::parallel_for("ml_dl_s4a_infer_gpu", Kokkos::RangePolicy<>(ex, 0, n_mem),
                    KOKKOS_LAMBDA(const int q) {
                        DlLiveMemberPod m = dpods[q];
                        const int i = m.idx;
                        if(m.aborted || m.consumed || i < 0 || i >= n_p || !((double)kp[i].Mass > 0.0)) {return;}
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
                            const double sx = dl_clamp_scaled_res(pr[d]);
                            const double sv = dl_clamp_scaled_res(pr[3 + d]);
                            dx_loc[d] = sx * h_len;
                            dv_loc[d] = sv * v_sc;
                        }
                        m.h_len = h_len;
                        for(int d = 0; d < 3; d++) {
                            m.dx_res[d] = dx_loc[0]*e1[d] + dx_loc[1]*e2[d] + dx_loc[2]*e3[d];
                            m.dv_res[d] = dv_loc[0]*e1[d] + dv_loc[1]*e2[d] + dv_loc[2]*e3[d];
                        }
                        dpods[q] = m;
                    });
                Kokkos::deep_copy(ex,
                    Kokkos::View<DlLiveMemberPod*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.win_members.data(), (size_t)n_mem),
                    Kokkos::View<const DlLiveMemberPod*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.d_mem_pods, (size_t)n_mem));
                ex.fence("ml_dl_s4a_infer_d2h");
            } else {
                for(int q = 0; q < n_mem; q++) {
                    DlLiveMemberPod &m = g_dl_ctx.win_members[(size_t)q];
                    const int i = m.idx;
                    if(m.aborted || m.consumed || i < 0 || i >= NumPart || !((double)P[i].Mass > 0.0)) {continue;}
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
                        const double sx = dl_clamp_scaled_res(pr[d]);
                        const double sv = dl_clamp_scaled_res(pr[3 + d]);
                        dx_loc[d] = sx * h_len; dv_loc[d] = sv * v_sc;
                    }
                    m.h_len = h_len;
                    for(int d = 0; d < 3; d++) {
                        m.dx_res[d] = dx_loc[0]*e1[d] + dx_loc[1]*e2[d] + dx_loc[2]*e3[d];
                        m.dv_res[d] = dv_loc[0]*e1[d] + dv_loc[1]*e2[d] + dv_loc[2]*e3[d];
                    }
                }
            }
        }
        g_dl_ctx.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_clk).count();
        return;
    }

    /* Branch B: Forward native shadow audit capture at t_0 (passive, ZERO writes! Samples ONLY eligible members!) */
    if(!primary_window_active && g_dl_ctx.shadow.active && ti_now == g_dl_ctx.shadow.ti_beg && g_dl_ctx.shadow.samples.empty()) {
        DlShadowSlot &sh = g_dl_ctx.shadow;
        const int n_got = (int)sh.elig_indices.size();
        std::vector<DlGpuOpenPod> pods;
        if(n_got > 0 && use_gpu) {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            const Kokkos::DefaultExecutionSpace ex{};
            int *d_pick = (int *)gizmo_gpu_alloc_device((size_t)n_got * sizeof(int), "ml_dl_sp");
            DlGpuOpenPod *d_op = (DlGpuOpenPod *)gizmo_gpu_alloc_device((size_t)n_got * sizeof(DlGpuOpenPod), "ml_dl_op");
            if(d_pick && d_op) {
                Kokkos::deep_copy(ex,
                    Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_pick, (size_t)n_got),
                    Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(sh.elig_indices.data(), (size_t)n_got));
                const struct particle_data *kp = P;
                const struct gas_cell_data *kc = CellP;
                const int n_p = NumPart, n_g = N_gas;
                const double tb_int = (double)All.Timebase_interval;
                const double cf_hub = (All.ComovingIntegrationOn != 0 && All.cf_hubble_a > 0.0) ? (double)All.cf_hubble_a : 1.0;
                const double gk_per_dt = (sh.dt_phys > 0.0) ? (sh.gk_w / sh.dt_phys) : 1.0;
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
                Kokkos::parallel_for("ml_dl_sh_pack", Kokkos::RangePolicy<>(ex, 0, n_got),
                    KOKKOS_LAMBDA(const int q) {
                        const int i = d_pick[q];
                        DlGpuOpenPod o{};
                        if(i < 0 || i >= n_p || !((double)kp[i].Mass > 0.0)) {d_op[q] = o; return;}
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
                        o.orig_bin = bi;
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
            if(d_pick) {gizmo_gpu_free_device(d_pick);}
            if(d_op)   {gizmo_gpu_free_device(d_op);}
        } else if(n_got > 0) {
            const double tb_int = (double)All.Timebase_interval;
            const double cf_hub = (All.ComovingIntegrationOn != 0 && All.cf_hubble_a > 0.0) ? (double)All.cf_hubble_a : 1.0;
            const double gk_per_dt = (sh.dt_phys > 0.0) ? (sh.gk_w / sh.dt_phys) : 1.0;
            pods.reserve((size_t)n_got);
            for(int i : sh.elig_indices) {
                if(i < 0 || i >= NumPart || !((double)P[i].Mass > 0.0)) {continue;}
                DlGpuOpenPod o{};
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
                const double hk = (P[i].Type == 0 && (double)P[i].KernelRadius > 0.0)
                                ? (double)P[i].KernelRadius : (double)ForceSoftening_KernelRadius(i);
                o.h_len = (hk > 1.0e-12) ? hk : 1.0e-12;
                const int bi = (int)P[i].TimeBin;
                o.orig_bin = bi;
                const double dti_p = (bi > 0) ? ((double)(1LL << bi) * tb_int / cf_hub) : (tb_int / cf_hub);
                o.dt_loc = (dti_p > 1.0e-30) ? dti_p : 1.0e-30;
                o.gk_loc = o.dt_loc * gk_per_dt;
                if(P[i].Type == 0 && i < N_gas) {
                    o.cs0 = (double)CellP[i].effective_soundspeed();
                    o.divv0 = (double)P[i].Particle_DivVel;
                    o.u0 = std::max(1.0e-30, (double)CellP[i].InternalEnergy);
                }
                pods.push_back(o);
            }
        }
        sh.elig_indices.clear();
        const double jmp_f = 0.25 * (double)sh.jmp;
        for(const DlGpuOpenPod &o : pods) {
            if(!o.valid) {continue;}
            DlSampleOpen rec{};
            rec.key.id = o.id; rec.key.id_child = o.id_child; rec.key.id_gen = o.id_gen;
            rec.slot_hint = o.slot_hint; rec.ptype = o.ptype; rec.orig_bin = o.orig_bin;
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

/* Single shared per-member close-time residual application helper (used by both GPU and Host paths). */
KOKKOS_INLINE_FUNCTION
static double dl_apply_close_residual_member(const DlLiveMemberPod &m,
                                             double dxc0, double dxc1, double dxc2,
                                             double dvc0, double dvc1, double dvc2,
                                             int n_g, integertime ti_cur,
                                             struct particle_data *kp,
                                             struct gas_cell_data *kc)
{
    const int i = m.idx;
    const double mi = m.mass;
    const double dx[3] = {m.dx_res[0] - dxc0, m.dx_res[1] - dxc1, m.dx_res[2] - dxc2};
    const double dv[3] = {m.dv_res[0] - dvc0, m.dv_res[1] - dvc1, m.dv_res[2] - dvc2};
    const double dx_norm = sqrt(dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2]);
    const double hl = (m.h_len > 1.0e-12) ? m.h_len : 1.0e-12;
    const double r_h = dx_norm / hl;
    for(int d = 0; d < 3; d++) {
        kp[i].Pos[d] += dx[d];
        kp[i].Vel[d] += dv[d];
        kp[i].dp[d]  += mi * dv[d];
    }
#if defined(ML_NEURAL_POTENTIAL) && defined(PMGRID)
    if(kp[i].PM_AnchorState != 0u) {
        for(int d = 0; d < 3; d++) {kp[i].PM_Disp_Anchor[d] += dx[d];}
    }
#endif
    if(kp[i].Type == 0 && i < n_g) {
        for(int d = 0; d < 3; d++) {
            kc[i].VelPred[d] += dv[d];
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            kc[i].ParticleVel[d] += dv[d];
#endif
        }
#ifdef GENERAL_RELATIVITY
        set_metric_coefficients(kp[i].Pos, &(kc[i].gr));
#endif
    }
    apply_special_boundary_conditions_P(i, mi, 0, ti_cur, kp, kc);
    return r_h;
}

/* Hook 3: called in ml_superstep_close_due_windows() AT t_1 right after move_particles(),
 * BEFORE domain_Decomposition, compute_grav_accelerations, compute_hydro, and do_second_halfstep_kick!
 * Applies zero-sum COM + momentum projected (dx_res, dv_res) ONCE at t_1, runs native boundary
 * reflection/wrap/outflow, and synchronizes kept tree + gas spatial index collectively! */
static inline void ml_dist_live_close_due_windows(int ss_mode)
{
    if(ss_mode != 1 || !g_dl_ctx.win_open) {return;}
    const int64_t ti_now = (int64_t)All.Ti_Current;
    if(ti_now < g_dl_ctx.win_ti_end) {return;}
    const auto t0_clk = std::chrono::steady_clock::now();

    const int s_idx = g_dl_ctx.win_jmp - 1;
    const bool had_ml = g_dl_ctx.win_used_ml;
    const int n_mem = (int)g_dl_ctx.win_members.size();

    /* Collect surviving non-aborted, non-consumed members & audit n_members_lost == 0.
     * When dl_use_gpu(), run validation, COM/momentum reductions, residual application, and
     * boundary handling directly on device (zero host HMM faults on P[]/CellP[] in hot loops). */
    std::vector<int> surv_q;
    std::vector<int> surv_idx;
    double loc_cm[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; /* [sum m*dx[3], sum m*dv[3], sum m] */
    int loc_moved_gas = 0;
    long long n_surv_loc = 0;
    double loc_max_dx_h = 0.0;
    const bool use_gpu_close = (n_mem > 0) && dl_use_gpu() &&
                               dl_ensure_mem_pods((size_t)n_mem) &&
                               (!had_ml || dl_ensure_act_bufs(n_mem));

    if(use_gpu_close) {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        const Kokkos::DefaultExecutionSpace ex{};
        Kokkos::deep_copy(ex,
            Kokkos::View<DlLiveMemberPod*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.d_mem_pods, (size_t)n_mem),
            Kokkos::View<const DlLiveMemberPod*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.win_members.data(), (size_t)n_mem));
        DlLiveMemberPod *dp = g_dl_ctx.d_mem_pods;
        int *d_flag = had_ml ? g_dl_ctx.d_nb_buf : nullptr;
        const struct particle_data *kp = P;
        const int n_p = NumPart;
        const bool do_ml = had_ml;
        long long l_lost = 0, l_cons = 0, l_surv = 0, l_mgas = 0;
        double cm0 = 0.0, cm1 = 0.0, cm2 = 0.0;
        Kokkos::parallel_reduce("ml_dl_s4a_close_chk_gpu", Kokkos::RangePolicy<>(ex, 0, n_mem),
            KOKKOS_LAMBDA(const int q, long long &lost_c, long long &cons_c, long long &surv_c, long long &mgas_c,
                          double &sdx0, double &sdx1, double &sdx2) {
                DlLiveMemberPod m = dp[q];
                if(d_flag) {d_flag[q] = 0;}
                if(m.aborted || m.consumed) {return;}
                const int i = m.idx;
                if(i < 0 || i >= n_p ||
                   (uint64_t)kp[i].ID != m.id || (uint64_t)kp[i].ID_child_number != m.id_child ||
                   (uint64_t)kp[i].ID_generation != m.id_gen) {
                    lost_c++;
                    return;
                }
                const double mi = (double)kp[i].Mass;
                if(!(mi > 0.0)) {
                    cons_c++;
                    return;
                }
                surv_c++;
                if(do_ml) {
                    if(d_flag) {d_flag[q] = 1;}
                    dp[q].mass = mi;
                    sdx0 += mi * m.dx_res[0];
                    sdx1 += mi * m.dx_res[1];
                    sdx2 += mi * m.dx_res[2];
                    if(kp[i].Type == 0) {mgas_c++;}
                }
            }, Kokkos::Sum<long long>(l_lost), Kokkos::Sum<long long>(l_cons),
               Kokkos::Sum<long long>(l_surv), Kokkos::Sum<long long>(l_mgas),
               Kokkos::Sum<double>(cm0), Kokkos::Sum<double>(cm1), Kokkos::Sum<double>(cm2));
        g_dl_ctx.stat_members_lost     += l_lost;
        g_dl_ctx.stat_members_consumed += l_cons;
        n_surv_loc = l_surv;
        if(had_ml && l_surv > 0) {
            double cm3 = 0.0, cm4 = 0.0, cm5 = 0.0, cm6 = 0.0;
            Kokkos::parallel_reduce("ml_dl_s4a_close_mom_gpu", Kokkos::RangePolicy<>(ex, 0, n_mem),
                KOKKOS_LAMBDA(const int q, double &sdv0, double &sdv1, double &sdv2, double &sm) {
                    if(d_flag[q] == 0) {return;}
                    const DlLiveMemberPod m = dp[q];
                    const double mi = m.mass;
                    sdv0 += mi * m.dv_res[0];
                    sdv1 += mi * m.dv_res[1];
                    sdv2 += mi * m.dv_res[2];
                    sm   += mi;
                }, Kokkos::Sum<double>(cm3), Kokkos::Sum<double>(cm4),
                   Kokkos::Sum<double>(cm5), Kokkos::Sum<double>(cm6));
            loc_cm[0] = cm0; loc_cm[1] = cm1; loc_cm[2] = cm2;
            loc_cm[3] = cm3; loc_cm[4] = cm4; loc_cm[5] = cm5; loc_cm[6] = cm6;
            loc_moved_gas = (l_mgas > 0) ? 1 : 0;
        }
    } else if(n_mem > 0) {
        surv_q.reserve((size_t)n_mem);
        surv_idx.reserve((size_t)n_mem);
        for(int q = 0; q < n_mem; q++) {
            auto &m = g_dl_ctx.win_members[(size_t)q];
            if(m.aborted || m.consumed) {continue;}
            const int i = m.idx;
            if(i < 0 || i >= NumPart ||
               (uint64_t)P[i].ID != m.id || (uint64_t)P[i].ID_child_number != m.id_child ||
               (uint64_t)P[i].ID_generation != m.id_gen) {
                g_dl_ctx.stat_members_lost++;
                continue;
            }
            if(!((double)P[i].Mass > 0.0)) {
                m.consumed = 1u;
                g_dl_ctx.stat_members_consumed++;
                continue;
            }
            const double mi = (double)P[i].Mass;
            m.mass = mi;
            surv_q.push_back(q);
            surv_idx.push_back(i);
            n_surv_loc++;
            if(had_ml) {
                for(int d = 0; d < 3; d++) {
                    loc_cm[d]     += mi * m.dx_res[d];
                    loc_cm[3 + d] += mi * m.dv_res[d];
                }
                loc_cm[6] += mi;
                if(P[i].Type == 0) {loc_moved_gas = 1;}
            }
        }
    }

    /* Collective projection & application (EVERY rank enters collectives regardless of local n_mem!) */
    if(had_ml) {
        double glob_cm[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        MPI_Allreduce(loc_cm, glob_cm, 7, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        int loc_has_surv = (n_surv_loc > 0 && glob_cm[6] > 0.0) ? 1 : 0;
        int glob_has_surv = 0, glob_moved_gas = 0;
        MPI_Allreduce(&loc_has_surv, &glob_has_surv, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_moved_gas, &glob_moved_gas, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);

        if(glob_has_surv && glob_cm[6] > 0.0) {
            const double dx_corr[3] = {glob_cm[0] / glob_cm[6], glob_cm[1] / glob_cm[6], glob_cm[2] / glob_cm[6]};
            const double dv_corr[3] = {glob_cm[3] / glob_cm[6], glob_cm[4] / glob_cm[6], glob_cm[5] / glob_cm[6]};
            if(use_gpu_close && n_surv_loc > 0) {
                const Kokkos::DefaultExecutionSpace ex{};
                const DlLiveMemberPod *dp = g_dl_ctx.d_mem_pods;
                const int *d_flag = g_dl_ctx.d_nb_buf;
                int *d_sidx = g_dl_ctx.d_act_buf;
                struct particle_data *kp = P;
                struct gas_cell_data *kc = CellP;
                const int n_g = N_gas;
                const integertime ti_cur = All.Ti_Current;
                const double dxc0 = dx_corr[0], dxc1 = dx_corr[1], dxc2 = dx_corr[2];
                const double dvc0 = dv_corr[0], dvc1 = dv_corr[1], dvc2 = dv_corr[2];
                Kokkos::parallel_reduce("ml_dl_s4a_close_apply_gpu", Kokkos::RangePolicy<>(ex, 0, n_mem),
                    KOKKOS_LAMBDA(const int q, double &mx) {
                        if(d_flag[q] == 0) {return;}
                        const double r_h = dl_apply_close_residual_member(
                            dp[q], dxc0, dxc1, dxc2, dvc0, dvc1, dvc2, n_g, ti_cur, kp, kc);
                        if(r_h > mx) {mx = r_h;}
                    }, Kokkos::Max<double>(loc_max_dx_h));
                int n_packed = 0;
                Kokkos::parallel_scan("ml_dl_s4a_close_pack_surv", Kokkos::RangePolicy<>(ex, 0, n_mem),
                    KOKKOS_LAMBDA(const int q, int &upd, const bool final_pass) {
                        const int fl = d_flag[q];
                        if(final_pass && fl != 0) {d_sidx[upd] = dp[q].idx;}
                        upd += fl;
                    }, n_packed);
                if(n_packed > 0) {
                    surv_idx.resize((size_t)n_packed);
                    Kokkos::deep_copy(ex,
                        Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(surv_idx.data(), (size_t)n_packed),
                        Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_sidx, (size_t)n_packed));
                    ex.fence("ml_dl_s4a_close_surv_d2h");
                }
            } else if(!use_gpu_close) {
                const int n_surv = (int)surv_q.size();
                for(int s = 0; s < n_surv; s++) {
                    const double r_h = dl_apply_close_residual_member(
                        g_dl_ctx.win_members[(size_t)surv_q[(size_t)s]],
                        dx_corr[0], dx_corr[1], dx_corr[2],
                        dv_corr[0], dv_corr[1], dv_corr[2],
                        N_gas, All.Ti_Current, P, CellP);
                    if(r_h > loc_max_dx_h) {loc_max_dx_h = r_h;}
                }
            }
            const int n_surv_sync = (int)surv_idx.size();
            if(n_surv_sync > 0) {
                host_walk_shadow_update_indices(surv_idx.data(), n_surv_sync);
                gpu_particles_arena_invalidate();
                gravity_note_set_positions(surv_idx.data(), n_surv_sync);
                gizmo_motion_bound_raise(surv_idx.data(), n_surv_sync);
            }
            /* Unconditional collective top-node flush BEFORE any t_1 gravity/hydro walk */
            gravity_flush_pending_motion_bounds();
            double glob_max_dx_h = 0.0;
            MPI_Allreduce(&loc_max_dx_h, &glob_max_dx_h, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            if(glob_max_dx_h > 0.05) {TreeReconstructFlag = 1;}
            if(glob_moved_gas) {gpu_step_sidx_invalidate_full();}
        }
    }

    for(const auto &m : g_dl_ctx.win_members) {
        if(m.idx >= 0 && (size_t)m.idx < g_dl_ctx.slot_to_win_mem.size()) {
            g_dl_ctx.slot_to_win_mem[(size_t)m.idx] = -1;
        }
    }
    g_dl_ctx.win_members.clear();
    g_dl_ctx.win_h_par.clear();
    g_dl_ctx.win_open        = false;
    g_dl_ctx.win_armed       = false;
    g_dl_ctx.win_used_ml     = false;
    g_dl_ctx.win_ml_ready    = false;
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

/* Single shared close-pod extraction helper (used by both GPU and Host shadow audit paths). */
KOKKOS_INLINE_FUNCTION
static DlGpuClosePod dl_pack_close_pod_one(int i, int n_p, int n_g,
                                           const struct particle_data *kp,
                                           const struct gas_cell_data *kc)
{
    DlGpuClosePod o{};
    if(i >= 0 && i < n_p && ((double)kp[i].Mass > 0.0)) {
        o.id = (uint64_t)kp[i].ID;
        o.id_child = (uint64_t)kp[i].ID_child_number;
        o.id_gen = (uint64_t)kp[i].ID_generation;
        o.ptype = (int)kp[i].Type;
        o.valid = 1;
        for(int d = 0; d < 3; d++) {
            o.x1[d] = (double)kp[i].Pos[d];
            o.v1[d] = (double)kp[i].Vel[d];
            double acc = (double)kp[i].GravAccel[d];
#ifdef PMGRID
            acc += (double)kp[i].GravPM[d];
#endif
            if(kp[i].Type == 0 && i < n_g) {acc += (double)kc[i].HydroAccel[d];}
            o.a1[d] = acc;
        }
        o.u1 = (kp[i].Type == 0 && i < n_g) ? (double)kc[i].InternalEnergy : 0.0;
    }
    return o;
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
    uint64_t leased_gen = 0ULL;
    bool has_ml = false;
    if(g_dl_ctx.op_kin_id >= 0) {
        const int eng_slot = std::min(s_idx, ML_DL_OP_SLOTS - 1);
        MlModelLease lease{};
        if(ml_engine_acquire_lease(g_dl_ctx.op_kin_id, eng_slot, 0ULL, lease, /*host_sync_only=*/true)) {
            leased_gen = lease.generation;
            cpar.assign(lease.arch.n_params, 0.0);
            has_ml = ml_engine_copy_leased_params_host(lease, cpar.data(), lease.arch.n_params);
            (void)ml_engine_release_lease_raw(lease, nullptr);
        }
    }
    uint64_t ml_pack_l[3] = {has_ml ? 1ULL : 0ULL, leased_gen, UINT64_MAX - leased_gen};
    uint64_t ml_pack_a[3] = {0ULL, 0ULL, 0ULL};
    MPI_Allreduce(ml_pack_l, ml_pack_a, 3, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
    has_ml = (ml_pack_a[0] != 0ULL && ml_pack_a[1] > 0ULL && ml_pack_a[1] == (UINT64_MAX - ml_pack_a[2]));
    const uint64_t uniform_gen = has_ml ? ml_pack_a[1] : 0ULL;

    const int nsamp = (int)sh.samples.size();
    int loc_flags[2] = {(exact_end && nsamp > 0) ? 1 : 0, topo_chg ? 1 : 0};
    int glob_flags[2] = {0, 0};
    MPI_Allreduce(loc_flags, glob_flags, 2, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    const bool glob_has_s   = (glob_flags[0] != 0) && exact_end;
    const bool topo_chg_any = (glob_flags[1] != 0);

    std::vector<double> loc_ex_b, loc_ev_b, loc_ex_m, loc_ev_m;
    std::vector<DlGpuClosePod> cpods;
    if(glob_has_s) {
        int cp_ok = 1;
        try {cpods.assign((size_t)nsamp, DlGpuClosePod{});} catch(...) {cp_ok = 0; cpods.clear();}
        int cp_ok_all = 0;
        MPI_Allreduce(&cp_ok, &cp_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(cp_ok_all) {
            if(!topo_chg_any) {
                /* Fast O(nsamp) direct slot_hint path when no rearrange/decomp occurred. */
                if(nsamp > 0 && dl_use_gpu()) {
                    std::vector<int> q_idx;
                    bool q_ok = true;
                    try {
                        q_idx.resize((size_t)nsamp);
                        for(int q = 0; q < nsamp; q++) {q_idx[(size_t)q] = sh.samples[(size_t)q].slot_hint;}
                    } catch(...) {q_ok = false; q_idx.clear();}
                    const size_t need_b = (size_t)nsamp * (sizeof(int) + sizeof(DlGpuClosePod));
                    if(q_ok && gizmo_device_has_room(need_b, 0.25)) {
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
                                    d_cp[q] = dl_pack_close_pod_one(d_qi[q], n_p, n_g, kp, kc);
                                });
                            Kokkos::deep_copy(ex,
                                Kokkos::View<DlGpuClosePod*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(cpods.data(), (size_t)nsamp),
                                Kokkos::View<const DlGpuClosePod*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cp, (size_t)nsamp));
                            ex.fence("ml_dl_sh_cp_d2h");
                        }
                        if(d_qi) {gizmo_gpu_free_device(d_qi);}
                        if(d_cp) {gizmo_gpu_free_device(d_cp);}
                    }
                } else if(nsamp > 0) {
                    for(int q = 0; q < nsamp; q++) {
                        cpods[(size_t)q] = dl_pack_close_pod_one(sh.samples[(size_t)q].slot_hint, NumPart, N_gas, P, CellP);
                    }
                }
            } else {
                /* Topology-invariant GPU/Host ID-keyed shadow close: survives rearrange, merge/split,
                 * and MPI domain decomposition by matching unique (ID, child, gen) keys against
                 * ActiveParticleList (O(N_samp_tot) Allgather of <=512*NTask keys + O(N_act log K) search;
                 * uniqueness census checks ActiveParticleList, which covers all genuine band members at ti_end). */
                int n_ranks = 1;
                MPI_Comm_size(MPI_COMM_WORLD, &n_ranks);
                int ok_l = 1;
                std::vector<DlShKeyEntry> loc_keys, all_keys, uniq_keys;
                std::vector<int> rcnt, rdisp;
                try {
                    rcnt.assign((size_t)n_ranks, 0);
                    rdisp.assign((size_t)n_ranks, 0);
                    loc_keys.resize((size_t)nsamp);
                    for(int q = 0; q < nsamp; q++) {
                        const auto &k = sh.samples[(size_t)q].key;
                        loc_keys[(size_t)q] = {k.id, k.id_child, k.id_gen, ThisTask, q};
                    }
                } catch(...) {ok_l = 0;}
                int ok_a = 0;
                MPI_Allreduce(&ok_l, &ok_a, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                if(ok_a) {
                    MPI_Allgather(&nsamp, 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
                    int n_gkeys = 0;
                    for(int rk = 0; rk < n_ranks; rk++) {rdisp[(size_t)rk] = n_gkeys; n_gkeys += rcnt[(size_t)rk];}
                    try {all_keys.resize((size_t)n_gkeys);} catch(...) {ok_l = 0;}
                    MPI_Allreduce(&ok_l, &ok_a, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                    if(ok_a && n_gkeys > 0) {
                        dl_allgatherv_pod(loc_keys.empty() ? nullptr : loc_keys.data(), nsamp,
                                          all_keys.data(), rcnt.data(), rdisp.data(),
                                          sizeof(DlShKeyEntry), MPI_COMM_WORLD);
                        auto kless = [](const DlShKeyEntry &a, const DlShKeyEntry &b) {
                            if(a.id != b.id) {return a.id < b.id;}
                            if(a.ch != b.ch) {return a.ch < b.ch;}
                            return a.gn < b.gn;
                        };
                        auto keq = [](const DlShKeyEntry &a, const DlShKeyEntry &b) {
                            return a.id == b.id && a.ch == b.ch && a.gn == b.gn;
                        };
                        std::sort(all_keys.begin(), all_keys.end(), kless);
                        try {
                            uniq_keys.reserve(all_keys.size());
                            size_t s = 0;
                            while(s < all_keys.size()) {
                                size_t e = s + 1;
                                while(e < all_keys.size() && keq(all_keys[s], all_keys[e])) {e++;}
                                if(e - s == 1u) {uniq_keys.push_back(all_keys[s]);}
                                s = e;
                            }
                        } catch(...) {ok_l = 0; uniq_keys.clear();}
                        MPI_Allreduce(&ok_l, &ok_a, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                    }
                    const int n_uk = (int)uniq_keys.size();
                    if(ok_a && n_uk > 0) {
                        std::vector<int> loc_mcnt, glob_mcnt, loc_mslot;
                        try {
                            loc_mcnt.assign((size_t)n_uk, 0);
                            glob_mcnt.assign((size_t)n_uk, 0);
                            loc_mslot.assign((size_t)n_uk, -1);
                        } catch(...) {ok_l = 0;}
                        MPI_Allreduce(&ok_l, &ok_a, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                        if(ok_a) {
                            const int n_act_c = (int)ActiveParticleList.size();
                            int census_ok_l = 1;
                            if(n_act_c > 0 && dl_use_gpu()) {
                                const size_t need_b = (size_t)n_uk * (sizeof(DlShKeyEntry) + 2u * sizeof(int));
                                if(!dl_ensure_act_bufs(n_act_c) || !gizmo_device_has_room(need_b, 0.25)) {
                                    census_ok_l = 0;
                                } else {
                                    GIZMO_GPU_ENSURE_ALL_FRESH();
                                    const Kokkos::DefaultExecutionSpace ex{};
                                    DlShKeyEntry *d_uk = (DlShKeyEntry *)gizmo_gpu_alloc_device((size_t)n_uk * sizeof(DlShKeyEntry), "ml_dl_sh_uk");
                                    int *d_mc = (int *)gizmo_gpu_alloc_device((size_t)n_uk * sizeof(int), "ml_dl_sh_mc");
                                    int *d_ms = (int *)gizmo_gpu_alloc_device((size_t)n_uk * sizeof(int), "ml_dl_sh_ms");
                                    if(!d_uk || !d_mc || !d_ms) {
                                        census_ok_l = 0;
                                    } else {
                                        Kokkos::deep_copy(ex,
                                            Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_dl_ctx.d_act_buf, (size_t)n_act_c),
                                            Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(ActiveParticleList.data(), (size_t)n_act_c));
                                        Kokkos::deep_copy(ex,
                                            Kokkos::View<DlShKeyEntry*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_uk, (size_t)n_uk),
                                            Kokkos::View<const DlShKeyEntry*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(uniq_keys.data(), (size_t)n_uk));
                                        Kokkos::deep_copy(ex,
                                            Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_mc, (size_t)n_uk),
                                            Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(loc_mcnt.data(), (size_t)n_uk));
                                        Kokkos::deep_copy(ex,
                                            Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_ms, (size_t)n_uk),
                                            Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(loc_mslot.data(), (size_t)n_uk));
                                        const int *da = g_dl_ctx.d_act_buf;
                                        const struct particle_data *kp = P;
                                        const int n_p = NumPart;
                                        Kokkos::parallel_for("ml_dl_sh_match_gpu", Kokkos::RangePolicy<>(ex, 0, n_act_c),
                                            KOKKOS_LAMBDA(const int k) {
                                                const int i = da[k];
                                                if(i < 0 || i >= n_p || !((double)kp[i].Mass > 0.0)) {return;}
                                                const int pos = dl_sh_key_find(d_uk, n_uk, (uint64_t)kp[i].ID,
                                                                               (uint64_t)kp[i].ID_child_number,
                                                                               (uint64_t)kp[i].ID_generation);
                                                if(pos >= 0) {
                                                    Kokkos::atomic_add(&d_mc[pos], 1);
                                                    Kokkos::atomic_store(&d_ms[pos], i);
                                                }
                                            });
                                        Kokkos::deep_copy(ex,
                                            Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(loc_mcnt.data(), (size_t)n_uk),
                                            Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_mc, (size_t)n_uk));
                                        Kokkos::deep_copy(ex,
                                            Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(loc_mslot.data(), (size_t)n_uk),
                                            Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_ms, (size_t)n_uk));
                                        ex.fence("ml_dl_sh_match_d2h");
                                    }
                                    if(d_uk) {gizmo_gpu_free_device(d_uk);}
                                    if(d_mc) {gizmo_gpu_free_device(d_mc);}
                                    if(d_ms) {gizmo_gpu_free_device(d_ms);}
                                }
                            } else if(n_act_c > 0) {
                                for(int k = 0; k < n_act_c; k++) {
                                    const int i = ActiveParticleList[(size_t)k];
                                    if(i < 0 || i >= NumPart || !((double)P[i].Mass > 0.0)) {continue;}
                                    const int pos = dl_sh_key_find(uniq_keys.data(), n_uk, (uint64_t)P[i].ID,
                                                                   (uint64_t)P[i].ID_child_number,
                                                                   (uint64_t)P[i].ID_generation);
                                    if(pos >= 0) {loc_mcnt[(size_t)pos]++; loc_mslot[(size_t)pos] = i;}
                                }
                            }
                            int census_ok_all = 0;
                            MPI_Allreduce(&census_ok_l, &census_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                            if(census_ok_all) {
                                MPI_Allreduce(loc_mcnt.data(), glob_mcnt.data(), n_uk, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

                                std::vector<int> hit_pos, hit_slot;
                                std::vector<DlGpuClosePod> hit_pods;
                                try {
                                    for(int pos = 0; pos < n_uk; pos++) {
                                        if(loc_mcnt[(size_t)pos] == 1 && glob_mcnt[(size_t)pos] == 1 && loc_mslot[(size_t)pos] >= 0) {
                                            hit_pos.push_back(pos);
                                            hit_slot.push_back(loc_mslot[(size_t)pos]);
                                        }
                                    }
                                    hit_pods.assign(hit_slot.size(), DlGpuClosePod{});
                                } catch(...) {ok_l = 0; hit_pos.clear(); hit_slot.clear(); hit_pods.clear();}
                                const int n_hits = (int)hit_slot.size();
                                if(ok_l && n_hits > 0) {
                                    if(dl_use_gpu()) {
                                        const size_t need_p = (size_t)n_hits * (sizeof(int) + sizeof(DlGpuClosePod));
                                        if(gizmo_device_has_room(need_p, 0.25)) {
                                            const Kokkos::DefaultExecutionSpace ex{};
                                            int *d_hi = (int *)gizmo_gpu_alloc_device((size_t)n_hits * sizeof(int), "ml_dl_sh_hi");
                                            DlGpuClosePod *d_hp = (DlGpuClosePod *)gizmo_gpu_alloc_device((size_t)n_hits * sizeof(DlGpuClosePod), "ml_dl_sh_hp");
                                            if(d_hi && d_hp) {
                                                Kokkos::deep_copy(ex,
                                                    Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_hi, (size_t)n_hits),
                                                    Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(hit_slot.data(), (size_t)n_hits));
                                                const struct particle_data *kp = P;
                                                const struct gas_cell_data *kc = CellP;
                                                const int n_p = NumPart, n_g = N_gas;
                                                Kokkos::parallel_for("ml_dl_sh_hit_pack_gpu", Kokkos::RangePolicy<>(ex, 0, n_hits),
                                                    KOKKOS_LAMBDA(const int h) {
                                                        d_hp[h] = dl_pack_close_pod_one(d_hi[h], n_p, n_g, kp, kc);
                                                    });
                                                Kokkos::deep_copy(ex,
                                                    Kokkos::View<DlGpuClosePod*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(hit_pods.data(), (size_t)n_hits),
                                                    Kokkos::View<const DlGpuClosePod*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_hp, (size_t)n_hits));
                                                ex.fence("ml_dl_sh_hp_d2h");
                                            }
                                            if(d_hi) {gizmo_gpu_free_device(d_hi);}
                                            if(d_hp) {gizmo_gpu_free_device(d_hp);}
                                        }
                                    } else {
                                        for(int h = 0; h < n_hits; h++) {
                                            hit_pods[(size_t)h] = dl_pack_close_pod_one(hit_slot[(size_t)h], NumPart, N_gas, P, CellP);
                                        }
                                    }
                                }
                                std::vector<int> s_cnt, s_disp, r_cnt, r_disp;
                                std::vector<DlShRoutedPod> s_rp;
                                try {
                                    s_cnt.assign((size_t)n_ranks, 0);
                                    s_disp.assign((size_t)n_ranks, 0);
                                    r_cnt.assign((size_t)n_ranks, 0);
                                    r_disp.assign((size_t)n_ranks, 0);
                                    for(int h = 0; h < n_hits; h++) {
                                        const int dst = uniq_keys[(size_t)hit_pos[(size_t)h]].src_rank;
                                        if(dst >= 0 && dst < n_ranks) {s_cnt[(size_t)dst]++;}
                                    }
                                    int stot = 0;
                                    for(int rk = 0; rk < n_ranks; rk++) {s_disp[(size_t)rk] = stot; stot += s_cnt[(size_t)rk];}
                                    s_rp.resize((size_t)stot);
                                    std::vector<int> cur = s_disp;
                                    for(int h = 0; h < n_hits; h++) {
                                        const auto &uk = uniq_keys[(size_t)hit_pos[(size_t)h]];
                                        if(uk.src_rank >= 0 && uk.src_rank < n_ranks) {
                                            s_rp[(size_t)cur[(size_t)uk.src_rank]++] = {uk.src_q, hit_pods[(size_t)h]};
                                        }
                                    }
                                } catch(...) {ok_l = 0;}
                                MPI_Allreduce(&ok_l, &ok_a, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                                if(ok_a) {
                                    MPI_Alltoall(s_cnt.data(), 1, MPI_INT, r_cnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
                                    int rtot = 0;
                                    for(int rk = 0; rk < n_ranks; rk++) {r_disp[(size_t)rk] = rtot; rtot += r_cnt[(size_t)rk];}
                                    std::vector<DlShRoutedPod> r_rp;
                                    try {r_rp.resize((size_t)rtot);} catch(...) {ok_l = 0;}
                                    MPI_Allreduce(&ok_l, &ok_a, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                                    if(ok_a) {
                                        dl_alltoallv_pod(s_rp.empty() ? nullptr : s_rp.data(), s_cnt.data(), s_disp.data(),
                                                         r_rp.empty() ? nullptr : r_rp.data(), r_cnt.data(), r_disp.data(),
                                                         sizeof(DlShRoutedPod), MPI_COMM_WORLD);
                                        for(const auto &rp : r_rp) {
                                            if(rp.src_q >= 0 && rp.src_q < nsamp) {cpods[(size_t)rp.src_q] = rp.pod;}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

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
                const double tgt[6] = {
                    (rx*rec.e1[0] + ry*rec.e1[1] + rz*rec.e1[2]) / rec.h_len,
                    (rx*rec.e2[0] + ry*rec.e2[1] + rz*rec.e2[2]) / rec.h_len,
                    (rx*rec.e3[0] + ry*rec.e3[1] + rz*rec.e3[2]) / rec.h_len,
                    (rvx*rec.e1[0] + rvy*rec.e1[1] + rvz*rec.e1[2]) / sh.v_scale,
                    (rvx*rec.e2[0] + rvy*rec.e2[1] + rvz*rec.e2[2]) / sh.v_scale,
                    (rvx*rec.e3[0] + rvy*rec.e3[1] + rvz*rec.e3[2]) / sh.v_scale
                };
                /* Only samples whose opening bin is exactly b_cut - jmp enter the certification
                 * histograms; base and ML errors are recorded as pairs (dl_hist_add maps nonfinite
                 * values to the worst histogram bin without censoring finite baseline samples). */
                const bool is_exact_depth = (rec.orig_bin == sh.b_cut - sh.jmp);
                if(is_exact_depth && std::isfinite(ex_b) && std::isfinite(ev_b)) {
                    loc_ex_b.push_back(ex_b);
                    loc_ev_b.push_back(ev_b);
                    if(has_ml) {
                        double pred[ML_DL_KIN_OUT] = {0.0};
                        dl_eval_mlp(cpar.data(), rec.feat, pred);
                        const double dx0 = tgt[0] - dl_clamp_scaled_res(pred[0]);
                        const double dx1 = tgt[1] - dl_clamp_scaled_res(pred[1]);
                        const double dx2 = tgt[2] - dl_clamp_scaled_res(pred[2]);
                        const double dv0 = tgt[3] - dl_clamp_scaled_res(pred[3]);
                        const double dv1 = tgt[4] - dl_clamp_scaled_res(pred[4]);
                        const double dv2 = tgt[5] - dl_clamp_scaled_res(pred[5]);
                        loc_ex_m.push_back(sqrt(dx0*dx0 + dx1*dx1 + dx2*dx2));
                        loc_ev_m.push_back(sqrt(dv0*dv0 + dv1*dv1 + dv2*dv2));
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
    }
    sh.samples.clear();

    /* Collectively merge rank-invariant global 64-bin log-spaced error histograms via MPI_SUM;
     * reset pending buffer on model generation or has_ml transitions so base & ML p95s always
     * compare the exact same sample population from a single model generation. */
    const int cur_has_ml_i = has_ml ? 1 : 0;
    if(js.pend_n > 0 && (js.pend_has_ml != cur_has_ml_i || js.pend_gen != uniform_gen)) {
        for(int b = 0; b < 4 * ML_DL_HIST_BINS; b++) {js.pend_hist[b] = 0;}
        js.pend_n = 0;
        js.pend_ml_n = 0;
    }
    int loc_n[2] = {(int)loc_ex_b.size(), (int)loc_ex_m.size()};
    int glob_n[2] = {0, 0};
    MPI_Allreduce(loc_n, glob_n, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if(glob_n[0] > 0) {
        int loc_h[4 * ML_DL_HIST_BINS] = {0}, glob_h[4 * ML_DL_HIST_BINS] = {0};
        for(double v : loc_ex_b) {dl_hist_add(loc_h + 0 * ML_DL_HIST_BINS, v);}
        for(double v : loc_ev_b) {dl_hist_add(loc_h + 1 * ML_DL_HIST_BINS, v);}
        for(double v : loc_ex_m) {dl_hist_add(loc_h + 2 * ML_DL_HIST_BINS, v);}
        for(double v : loc_ev_m) {dl_hist_add(loc_h + 3 * ML_DL_HIST_BINS, v);}
        MPI_Allreduce(loc_h, glob_h, 4 * ML_DL_HIST_BINS, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        for(int b = 0; b < 4 * ML_DL_HIST_BINS; b++) {js.pend_hist[b] += glob_h[b];}
        js.pend_n      += glob_n[0];
        js.pend_ml_n   += glob_n[1];
        js.pend_has_ml  = cur_has_ml_i;
        js.pend_gen     = uniform_gen;
    }
    if(js.pend_n >= ML_DL_MIN_CERT_N) {
        const double glob_p95[4] = {
            dl_hist_quantile(js.pend_hist + 0 * ML_DL_HIST_BINS, 0.95),
            dl_hist_quantile(js.pend_hist + 1 * ML_DL_HIST_BINS, 0.95),
            dl_hist_quantile(js.pend_hist + 2 * ML_DL_HIST_BINS, 0.95),
            dl_hist_quantile(js.pend_hist + 3 * ML_DL_HIST_BINS, 0.95)
        };
        const bool has_ml_cert = (js.pend_has_ml == 1 && js.pend_ml_n == js.pend_n);
        for(int b = 0; b < 4 * ML_DL_HIST_BINS; b++) {js.pend_hist[b] = 0;}
        js.pend_n      = 0;
        js.pend_ml_n   = 0;
        js.pend_has_ml = -1;
        js.pend_gen    = 0ULL;

        g_dl_ctx.stat_shadow_audits++;
        js.audit_wins++;
        js.last_base_p95x = glob_p95[0];
        js.last_base_p95v = glob_p95[1];
        /* Enable ML residual whenever Engine 1's neural flow-map beats classical base AND passes
         * the strict holdout gate (ML lease & GPU params are pre-acquired BEFORE TimeBin splice so
         * a use_ml_res window never falls back to uncertified classical base!). */
        if(has_ml_cert) {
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
        } else {
            js.audit_fail++;
            if(eff_x > ML_DL_OOD_P95_X || eff_v > ML_DL_OOD_P95_V) {
                js.certified = false;
                g_dl_ctx.stat_ood_stepdowns++;
            }
        }
        /* Recompute cur_jmp strictly as the largest contiguous certified prefix 1..J */
        int pref = 0;
        while(pref < ML_DL_MAX_JMP && g_dl_ctx.jmps[pref].certified) {pref++;}
        g_dl_ctx.cur_jmp = pref;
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
    if(g_dl_ctx.d_srows)      {gizmo_gpu_free_device(g_dl_ctx.d_srows);      g_dl_ctx.d_srows      = nullptr; g_dl_ctx.d_srows_cap      = 0u;}
    if(g_dl_ctx.d_sp_buf)     {gizmo_gpu_free_device(g_dl_ctx.d_sp_buf);     g_dl_ctx.d_sp_buf     = nullptr; g_dl_ctx.d_sp_buf_cap     = 0u;}
    if(g_dl_ctx.d_act_buf)    {gizmo_gpu_free_device(g_dl_ctx.d_act_buf);    g_dl_ctx.d_act_buf    = nullptr;}
    if(g_dl_ctx.d_nb_buf)     {gizmo_gpu_free_device(g_dl_ctx.d_nb_buf);     g_dl_ctx.d_nb_buf     = nullptr; g_dl_ctx.d_act_buf_cap    = 0u;}
    if(g_dl_ctx.d_mlp_params) {gizmo_gpu_free_device(g_dl_ctx.d_mlp_params); g_dl_ctx.d_mlp_params = nullptr; g_dl_ctx.d_mlp_params_cap = 0u;}

    double max_oh_ms = 0.0;
    long long loc_acc[3] = {g_dl_ctx.stat_midwin_aborts, g_dl_ctx.stat_members_consumed, g_dl_ctx.stat_members_lost};
    long long glob_acc[3] = {0, 0, 0};
    MPI_Reduce(&g_dl_ctx.overhead_ms_tot, &max_oh_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(loc_acc, glob_acc, 3, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if(ThisTask == 0 && (g_dl_ctx.stat_live_wins > 0 || g_dl_ctx.stat_shadow_audits > 0 || g_dl_ctx.stat_tierb_vetoes > 0)) {
        const double f_adm_sync = (g_dl_ctx.stat_f_adm_sync_den > 0)
            ? (100.0 * (double)g_dl_ctx.stat_f_adm_sync_num / (double)g_dl_ctx.stat_f_adm_sync_den) : 0.0;
        printf("ML_DIST_FLOW_LIVE summary (Selective Hierarchy Promotion): live_wins=%lld ml_res_wins=%lld "
               "promoted=%lld f_adm_sync=%.1f%% act_before=%lld act_after=%lld syncs_skipped=%lld syncs_removed=%lld "
               "max_jmp=%d cur_jmp=%d audits=%lld ood_stepdowns=%lld tierb_vetoes=%lld dup_vetoes=%lld "
               "wakeup_aborts=%lld consumed=%lld lost=%lld maxrank_oh=%.2f ms\n",
               g_dl_ctx.stat_live_wins, g_dl_ctx.stat_ml_res_wins,
               g_dl_ctx.stat_live_promoted, f_adm_sync,
               g_dl_ctx.stat_act_before_tot, g_dl_ctx.stat_act_after_tot,
               g_dl_ctx.stat_syncs_skipped, g_dl_ctx.stat_syncs_removed,
               g_dl_ctx.stat_max_jmp_live, g_dl_ctx.cur_jmp,
               g_dl_ctx.stat_shadow_audits, g_dl_ctx.stat_ood_stepdowns,
               g_dl_ctx.stat_tierb_vetoes, g_dl_ctx.stat_dup_key_vetoes,
               glob_acc[0], glob_acc[1], glob_acc[2], max_oh_ms);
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
static inline bool ml_dist_live_post_assign_vote(int, bool, bool, bool, int, bool, double, const double *, const double *) {return false;}
static inline void ml_dist_live_on_wakeup(int) {}
static inline void ml_dist_live_before_rearrange_or_decomp(void) {}
static inline void ml_dist_live_after_local_rearrange(void) {}
static inline void ml_dist_live_after_domain_decomp(void) {}
static inline void ml_dist_live_arm_drift_after_opening_kick(int, bool) {}
static inline void ml_dist_live_close_due_windows(int) {}
static inline void ml_dist_live_before_closing_kick(int, bool) {}
static inline void ml_dist_live_finalize_and_report(void) {}
#endif

} // namespace ml_dist_live

#endif /* GIZMO_ML_DIST_FLOW_LIVE_H */
