/* ============================================================================
 * GIZMO-ML Stage 4B-PM: Schema-Complete Audited Long-Range PM Predictor
 * (`src/ml/ml_pm_predictor.cc`)
 * ============================================================================ */

#include <mpi.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>
#include <chrono>
#include <type_traits>
#include <vector>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"

#ifdef ML_NEURAL_POTENTIAL

#include "ml_engine.h"
#include "ml_pm_predictor.h"

#ifdef PMGRID
#include "../gravity/pm_highres_region.h"
#include "../system/gpu_particles_arena.h"
#include <Kokkos_Core.hpp>
#endif

int g_ml_pm_mode_param = 0;

void ml_pm_set_mode(int mode)
{
    if(mode < 0 || mode > 4) {
        if(ThisTask == 0) {
            printf("WARNING: invalid MLPmMode=%d (expected 0..4); clamping to 0 (Native PM gravity).\n", mode);
            fflush(stdout);
        }
        mode = 0;
    }
    g_ml_pm_mode_param = mode;
}

int ml_pm_get_mode(void)
{
    return g_ml_pm_mode_param;
}

#ifdef PMGRID

namespace {

constexpr int ML_PM_IN_DIM       = 18;
constexpr int ML_PM_H_DIM        = 48;
constexpr int ML_PM_POT_HEADS    =
#ifdef EVALPOTENTIAL
    1;
#else
    0;
#endif
constexpr int ML_PM_TIDAL_HEADS  =
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
    6;
#else
    0;
#endif
constexpr int ML_PM_POT_OFF      = 3;
constexpr int ML_PM_TIDAL_OFF    = 3 + ML_PM_POT_HEADS;
constexpr int ML_PM_OUT_DIM      = 3 + ML_PM_POT_HEADS + ML_PM_TIDAL_HEADS; /* 3, 4, 9, or 10 */
constexpr int ML_PM_REC_STRIDE   = ML_PM_IN_DIM + ML_PM_OUT_DIM + 1;       /* <= 29 <= 32 */
constexpr int ML_PM_MAX_K        = 32;
constexpr int ML_PM_HIST_BINS    = 64;
constexpr double ML_PM_HIST_LMIN = -13.815510557964274; /* log(1e-6) */
constexpr double ML_PM_HIST_LMAX =   2.302585092994046; /* log(10.0) */
constexpr int ML_PM_SAMPLE_CAP   = 512;

/* Audit gates (strict bulk + 99.9% tail + work + net-force + potential + tidal) */
constexpr double ML_PM_GATE_P95_RMS     = 0.01;
constexpr double ML_PM_GATE_P99_RMS     = 0.03;
constexpr double ML_PM_GATE_P999_RMS    = 0.06;
constexpr double ML_PM_GATE_MAX_RMS     = 0.25;
constexpr double ML_PM_GATE_WEAK_P99    = 0.05;
constexpr double ML_PM_GATE_POT_P95     = 0.01;
constexpr double ML_PM_GATE_TIDAL_P95   = 0.02;
constexpr double ML_PM_GATE_WORK        = 0.005;
constexpr double ML_PM_GATE_NETFORCE    = 0.005;
constexpr double ML_PM_UNREADY_MFRAC    = 1.0e-4;

struct PmAuditMetrics {
    double p95      = 1.0;
    double p99      = 1.0;
    double p999     = 1.0;
    double weak_p99 = 1.0;
    double emax     = 1.0;
    double work     = 0.0;
    double fnet     = 0.0;
    double pot_p95  = 0.0;
    double tid_p95  = 0.0;
};

struct PmPredRec {
    float a[3];
#ifdef EVALPOTENTIAL
    float phi;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
    float t[6];
#endif
};

struct PmSampleRec {
    double feat[ML_PM_IN_DIM];
    double base_a[3];
    double e1[3], e2[3], e3[3];
    double a_rms_eff;
#ifdef EVALPOTENTIAL
    double base_phi;
    double sig_phi_eff;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
    double base_t[6];
    double sig_t_eff;
#endif
    int    idx;
    int    frame_mode; /* 0=zero, 1=collinear, 2=full */
    int    valid;
};

struct PmMeshGeomSig {
    double asmth[2] = {0.0, 0.0};
    double mesh_sz[2] = {0.0, 0.0};
    double corner[2][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    bool operator==(const PmMeshGeomSig &o) const {
        for(int g = 0; g < 2; g++) {
            if(asmth[g] != o.asmth[g] || mesh_sz[g] != o.mesh_sz[g]) {return false;}
            for(int d = 0; d < 3; d++) {if(corner[g][d] != o.corner[g][d]) {return false;}}
        }
        return true;
    }
    bool operator!=(const PmMeshGeomSig &o) const {return !(*this == o);}
};

struct PmCtx {
    bool          inited             = false;
    int           op_id              = -1;
    int           mode               = 0;

    /* Global anchor timeline (tau = Comoving ? log(a) : t) */
    int           anchor_level       = 0; /* 0=none, 1=1 anchor, 2=anchor+jerk ready */
    double        anchor_tau         = 0.0;
    double        prev_anchor_tau    = 0.0;
    double        dtau_prev          = 0.0;
    double        a_rms_anchor       = 1.0;
    double        sig_phi_anchor     = 1.0;
    double        sig_tidal_anchor   = 1.0;
    PmMeshGeomSig anchor_geom{};

    /* Certification state bound to (gen, params, y_scale, schema, K_pm, mesh_geom) */
    bool          cert_valid         = false;
    int           cert_k_pm          = 1;
    uint64_t      cert_gen           = 0ULL;
    PmMeshGeomSig cert_geom{};
    double        cert_dtau_max      = 0.0;
    double        cert_disp_p99_max  = 0.0;
    double        cert_y_scale[ML_PM_OUT_DIM] = {};
    std::vector<double> cert_params;

/* Live window tracking */
    int           live_k             = 0; /* 0..cert_k_pm-1 skips since anchor */
    int           live_wins_at_k     = 0;
    int           climb_backoff      = 1; /* exponential backoff (in passing windows) after failed K climb */

    /* Full-window interior shadow certification state (immutable frozen snapshot) */
    bool          sh_active          = false;
    bool          sh_is_climb        = false;
    int           sh_target_k        = 2;
    int           sh_k               = 0;
    bool          sh_all_pass        = true;
    uint64_t      sh_gen             = 0ULL;
    double        sh_dtau_max        = 0.0;
    double        sh_disp_p99_max    = 0.0;
    double        sh_y_scale[ML_PM_OUT_DIM] = {};
    std::vector<double> sh_params;
    int           cooldown_calls     = 0;

    /* Pre-evaluated prediction state for FREE window-end or shadow audit */
    bool          audit_pending      = false;
    bool          audit_eval_failed  = false;
    bool          audit_is_shadow    = false;
    double        audit_dtau         = 0.0;
    double        audit_disp_p99     = 0.0;
    double        audit_a_rms_eff    = 1.0;
    double        audit_sig_phi_eff  = 1.0;
    double        audit_sig_t_eff    = 1.0;

    /* Rolling training reservoir (unlimited retrains over run lifetime, gated only on !busy) */
    std::vector<double> train_rows;
    int                 train_n_rows = 0;
    long long           train_sub    = 0;
    double              last_sub_y_scale[ML_PM_OUT_DIM] = {};

    /* Reusable GPU buffers (never shrunk mid-run -> zero churn) */
    PmPredRec    *d_pred             = nullptr;
    size_t        d_pred_cap         = 0u;
    double       *d_params           = nullptr;
    size_t        d_params_cap       = 0u;
    double       *d_yscale           = nullptr;
    int          *d_hist             = nullptr;
    PmSampleRec  *d_samp             = nullptr;
#ifdef ADAPTIVE_TREEFORCE_UPDATE
    unsigned char *d_walked          = nullptr;
    size_t         d_walked_cap      = 0u;
#endif
    std::vector<PmPredRec> h_pred;

    /* Telemetry */
    long long     n_calls_total      = 0;
    long long     n_native_calls     = 0;
    long long     n_live_skips       = 0;
    long long     n_shadow_audits    = 0;
    long long     n_window_audits    = 0;
    long long     n_audit_pass       = 0;
    long long     n_audit_fail       = 0;
    long long     n_geom_resets      = 0;
    long long     n_split_inherited  = 0;
    long long     n_fallback_bounds  = 0;
    long long     n_fallback_unready = 0;
    long long     n_fallback_ood     = 0;
    double        last_unready_mfrac = 0.0;
    long long     last_n_unready     = 0;
    double        max_native_fnet    = 0.0;
    double        last_aud_p95       = 0.0;
    double        last_aud_p99       = 0.0;
    double        last_aud_p999      = 0.0;
    double        last_aud_weak_p99  = 0.0;
    double        last_aud_max       = 0.0;
    double        last_aud_work      = 0.0;
    double        last_aud_fnet      = 0.0;
    double        last_aud_pot_p95   = 0.0;
    double        last_aud_tid_p95   = 0.0;
    double        overhead_ms_tot    = 0.0;

    /* Synchronized post-gravity_tree tidal audit deferral (ensures 100% fresh tidal_tensorps) */
    bool          deferred_tidal_audit = false;
    bool          deferred_pass_fp     = false;
    bool          deferred_is_shadow   = false;
    bool          deferred_use_gpu     = false;
    int           deferred_n_p         = 0;
    double        deferred_tau         = 0.0;
    double        deferred_sig_tidal   = 0.0;
    PmMeshGeomSig deferred_geom{};
    PmAuditMetrics deferred_am{};
};

static PmCtx g_pm;

static inline bool pm_use_gpu(void)
{
    return (!std::is_same<Kokkos::DefaultExecutionSpace::memory_space, Kokkos::HostSpace>::value &&
            gizmo_particle_storage_device_reads_in_place() && NumPart >= 1024);
}

static inline double pm_current_tau(void)
{
    if(All.ComovingIntegrationOn != 0) {
        return log(std::max((double)All.Time, 1.0e-30));
    }
    return (double)All.Time;
}

static inline PmMeshGeomSig pm_capture_geom_sig(void)
{
    PmMeshGeomSig s{};
    s.asmth[0] = (double)All.Asmth[0];
    s.asmth[1] = (double)All.Asmth[1];
#if !defined(BOX_PERIODIC) || defined(PM_PLACEHIGHRESREGION)
    s.mesh_sz[0] = (double)All.TotalMeshSize[0];
    s.mesh_sz[1] = (double)All.TotalMeshSize[1];
    for(int d = 0; d < 3; d++) {
        s.corner[0][d] = (double)All.Corner[0][d];
        s.corner[1][d] = (double)All.Corner[1][d];
    }
#else
    s.mesh_sz[0] = (double)All.BoxSize;
#endif
    return s;
}

KOKKOS_INLINE_FUNCTION
static double pm_particle_rs(int ptype, const Vec3<MyDouble> &pos, double asmth0, double asmth1, int &is_hr_out)
{
    is_hr_out = 0;
    double rs = (asmth0 > 1.0e-30) ? asmth0 : 1.0e-30;
#ifdef PM_PLACEHIGHRESREGION
    if(pmforce_is_particle_high_res(ptype, pos)) {
        is_hr_out = 1;
        if(asmth1 > 1.0e-30 && asmth1 < rs) {rs = asmth1;}
    }
#else
    (void)ptype; (void)pos; (void)asmth1;
#endif
    return rs;
}

/* Shared deterministic orthonormal basis + finite feature builder (Codex R13 P1-1 & R9 P1-3) */
KOKKOS_INLINE_FUNCTION
static int pm_build_frame_and_features(const double a0[3], const double j0[3], const double dx_rel[3],
                                       double a_rms_eff, double dtau, double dtau_prev,
                                       double rs_i, double asmth0, int is_hr, int ptype,
                                       double e1[3], double e2[3], double e3[3],
                                       double feat[ML_PM_IN_DIM])
{
    const double an = sqrt(a0[0]*a0[0] + a0[1]*a0[1] + a0[2]*a0[2]);
    const double jn = sqrt(j0[0]*j0[0] + j0[1]*j0[1] + j0[2]*j0[2]);
    const double dtau_safe = (dtau > 1.0e-30) ? dtau : 1.0e-30;
    const double j_thresh  = 1.0e-12 * a_rms_eff / dtau_safe;

    int frame_mode = 0; /* 0 = zero/degenerate a0, 1 = collinear, 2 = full */
    double ah_dot_jh = 0.0;
    double jp[3] = {0.0, 0.0, 0.0};
    double jpn = 0.0;

    if(an > 1.0e-12 * a_rms_eff) {
        e1[0] = a0[0] / an; e1[1] = a0[1] / an; e1[2] = a0[2] / an;
        frame_mode = 1;
        if(jn > j_thresh) {
            const double dot_aj = (a0[0]*j0[0] + a0[1]*j0[1] + a0[2]*j0[2]) / (an * jn);
            ah_dot_jh = (dot_aj < -1.0) ? -1.0 : ((dot_aj > 1.0) ? 1.0 : dot_aj);
            const double j_par = j0[0]*e1[0] + j0[1]*e1[1] + j0[2]*e1[2];
            jp[0] = j0[0] - j_par * e1[0];
            jp[1] = j0[1] - j_par * e1[1];
            jp[2] = j0[2] - j_par * e1[2];
            jpn = sqrt(jp[0]*jp[0] + jp[1]*jp[1] + jp[2]*jp[2]);
            if(jpn > 1.0e-6 * (jn + 1.0e-30)) {
                e2[0] = jp[0] / jpn; e2[1] = jp[1] / jpn; e2[2] = jp[2] / jpn;
                frame_mode = 2;
            }
        }
    } else {
        e1[0] = 1.0; e1[1] = 0.0; e1[2] = 0.0;
        frame_mode = 0;
    }

    /* Deterministic orthonormal completion for zero/collinear inputs BEFORE any division/projection */
    if(frame_mode < 2) {
        const double ax = fabs(e1[0]), ay = fabs(e1[1]), az = fabs(e1[2]);
        double ref[3] = {0.0, 0.0, 0.0};
        if(ax <= ay && ax <= az)      {ref[0] = 1.0;}
        else if(ay <= az)             {ref[1] = 1.0;}
        else                          {ref[2] = 1.0;}
        const double rd = ref[0]*e1[0] + ref[1]*e1[1] + ref[2]*e1[2];
        double u2[3] = {ref[0] - rd*e1[0], ref[1] - rd*e1[1], ref[2] - rd*e1[2]};
        const double u2n = sqrt(u2[0]*u2[0] + u2[1]*u2[1] + u2[2]*u2[2]);
        if(u2n > 1.0e-30) {
            e2[0] = u2[0] / u2n; e2[1] = u2[1] / u2n; e2[2] = u2[2] / u2n;
        } else {
            e2[0] = 0.0; e2[1] = 1.0; e2[2] = 0.0;
        }
    }
    e3[0] = e1[1]*e2[2] - e1[2]*e2[1];
    e3[1] = e1[2]*e2[0] - e1[0]*e2[2];
    e3[2] = e1[0]*e2[1] - e1[1]*e2[0];

    const double fa_ratio = (an / a_rms_eff > 1.0e-6) ? (an / a_rms_eff) : 1.0e-6;
    const double fj_ratio = (jn * dtau / a_rms_eff > 1.0e-6) ? (jn * dtau / a_rms_eff) : 1.0e-6;
    const double dt_ratio = (dtau_prev > 1.0e-30) ? (dtau / dtau_prev) : 1.0;
    const double dt_r_cl  = (dt_ratio > 1.0e-3) ? ((dt_ratio < 1.0e3) ? dt_ratio : 1.0e3) : 1.0e-3;
    const double dx_n     = sqrt(dx_rel[0]*dx_rel[0] + dx_rel[1]*dx_rel[1] + dx_rel[2]*dx_rel[2]);
    const double rs_safe  = (rs_i > 1.0e-30) ? rs_i : 1.0e-30;
    const double asm0_s   = (asmth0 > 1.0e-30) ? asmth0 : 1.0e-30;
    const double rs_rat   = (rs_safe / asm0_s > 1.0e-6) ? (rs_safe / asm0_s) : 1.0e-6;

    feat[0]  = tanh(0.2 * log(fa_ratio));
    feat[1]  = tanh(0.2 * log(fj_ratio));
    feat[2]  = ah_dot_jh;
    feat[3]  = tanh(jpn * dtau / (an + 1.0e-6 * a_rms_eff));
    feat[4]  = tanh(0.5 * log(dt_r_cl));
    feat[5]  = tanh(dx_n / rs_safe);
    feat[6]  = tanh((dx_rel[0]*e1[0] + dx_rel[1]*e1[1] + dx_rel[2]*e1[2]) / rs_safe);
    feat[7]  = tanh((dx_rel[0]*e2[0] + dx_rel[1]*e2[1] + dx_rel[2]*e2[2]) / rs_safe);
    feat[8]  = tanh((dx_rel[0]*e3[0] + dx_rel[1]*e3[1] + dx_rel[2]*e3[2]) / rs_safe);
    feat[9]  = tanh(0.25 * log(rs_rat));
    feat[10] = is_hr ? 1.0 : -1.0;
    feat[11] = tanh(dt_r_cl - 1.0);
    for(int t = 0; t < 6; t++) {feat[12 + t] = (ptype == t) ? 1.0 : 0.0;}

    /* Degenerate-output mask: if |a0| <= 1e-6 * a_rms_eff force frame_mode=0 */
    if(an <= 1.0e-6 * a_rms_eff) {frame_mode = 0;}
    return frame_mode;
}

KOKKOS_INLINE_FUNCTION
static void pm_eval_mlp(const double *p, const double xin[ML_PM_IN_DIM], double yout[ML_PM_OUT_DIM])
{
    double h0[ML_PM_H_DIM], h1[ML_PM_H_DIM];
    const double *w0 = p;
    const double *b0 = w0 + ML_PM_H_DIM * ML_PM_IN_DIM;
    for(int o = 0; o < ML_PM_H_DIM; o++) {
        double s = b0[o];
        const double *r = w0 + o * ML_PM_IN_DIM;
        for(int k = 0; k < ML_PM_IN_DIM; k++) {s += r[k] * xin[k];}
        h0[o] = tanh(s);
    }
    const double *w1 = b0 + ML_PM_H_DIM;
    const double *b1 = w1 + ML_PM_H_DIM * ML_PM_H_DIM;
    for(int o = 0; o < ML_PM_H_DIM; o++) {
        double s = b1[o];
        const double *r = w1 + o * ML_PM_H_DIM;
        for(int k = 0; k < ML_PM_H_DIM; k++) {s += r[k] * h0[k];}
        h1[o] = tanh(s);
    }
    const double *w2 = b1 + ML_PM_H_DIM;
    const double *b2 = w2 + ML_PM_OUT_DIM * ML_PM_H_DIM;
    for(int o = 0; o < ML_PM_OUT_DIM; o++) {
        double s = b2[o];
        const double *r = w2 + o * ML_PM_H_DIM;
        for(int k = 0; k < ML_PM_H_DIM; k++) {s += r[k] * h1[k];}
        yout[o] = s;
    }
}

/* Exact matched conservative log-histogram:
 *   bin 0                     = [0, 1e-6]                 -> upper edge 1e-6
 *   bin b in [1..N-2]         = (e_{b-1}, e_b]            -> upper edge e_b = exp(LMIN + b/(N-2)*(LMAX-LMIN))
 *   bin N-1 (overflow or NaN) = (10.0, +inf)              -> conservative upper bound 1e30 */
KOKKOS_INLINE_FUNCTION
static int pm_hist_bin(double val)
{
    if(!(val == val) || val > 10.0) {return ML_PM_HIST_BINS - 1;}
    if(val <= 1.0e-6) {return 0;}
    const int n_int = ML_PM_HIST_BINS - 2;
    const double t = (log(val) - ML_PM_HIST_LMIN) / (ML_PM_HIST_LMAX - ML_PM_HIST_LMIN);
    int b = 1 + (int)floor(t * (double)n_int);
    if(b < 1) {b = 1;} else if(b > n_int) {b = n_int;}
    return b;
}

static inline double pm_hist_upper_quantile(const long long h[ML_PM_HIST_BINS], double q)
{
    long long tot = 0;
    for(int b = 0; b < ML_PM_HIST_BINS; b++) {tot += h[b];}
    if(tot <= 0) {return 0.0;}
    const long long target = std::max<long long>(1, (long long)ceil(q * (double)tot));
    const int n_int = ML_PM_HIST_BINS - 2;
    long long acc = 0;
    for(int b = 0; b < ML_PM_HIST_BINS; b++) {
        acc += h[b];
        if(acc >= target) {
            if(b == 0) {return 1.0e-6;}
            if(b >= ML_PM_HIST_BINS - 1) {return 1.0e30;}
            const double lf = ML_PM_HIST_LMIN + ((double)b / (double)n_int) * (ML_PM_HIST_LMAX - ML_PM_HIST_LMIN);
            return exp(lf);
        }
    }
    return 1.0e30;
}

#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
/* Pack/unpack symmetric 3x3 tidal tensor <-> 6 components (xx, yy, zz, xy, xz, yz) */
KOKKOS_INLINE_FUNCTION
static void pm_tidal_rotate_local_to_global(const double loc6[6],
                                            const double e1[3], const double e2[3], const double e3[3],
                                            double glob6[6])
{
    const double R[3][3] = {
        {e1[0], e2[0], e3[0]},
        {e1[1], e2[1], e3[1]},
        {e1[2], e2[2], e3[2]}
    };
    const double L[3][3] = {
        {loc6[0], loc6[3], loc6[4]},
        {loc6[3], loc6[1], loc6[5]},
        {loc6[4], loc6[5], loc6[2]}
    };
    double RL[3][3] = {{0.0}};
    for(int r = 0; r < 3; r++) {
        for(int c = 0; c < 3; c++) {
            RL[r][c] = R[r][0]*L[0][c] + R[r][1]*L[1][c] + R[r][2]*L[2][c];
        }
    }
    double G[3][3] = {{0.0}};
    for(int r = 0; r < 3; r++) {
        for(int c = 0; c < 3; c++) {
            G[r][c] = RL[r][0]*R[c][0] + RL[r][1]*R[c][1] + RL[r][2]*R[c][2];
        }
    }
    glob6[0] = G[0][0]; glob6[1] = G[1][1]; glob6[2] = G[2][2];
    glob6[3] = G[0][1]; glob6[4] = G[0][2]; glob6[5] = G[1][2];
}

KOKKOS_INLINE_FUNCTION
static void pm_tidal_rotate_global_to_local(const double glob6[6],
                                            const double e1[3], const double e2[3], const double e3[3],
                                            double loc6[6])
{
    const double RT[3][3] = {
        {e1[0], e1[1], e1[2]},
        {e2[0], e2[1], e2[2]},
        {e3[0], e3[1], e3[2]}
    };
    const double G[3][3] = {
        {glob6[0], glob6[3], glob6[4]},
        {glob6[3], glob6[1], glob6[5]},
        {glob6[4], glob6[5], glob6[2]}
    };
    double RTG[3][3] = {{0.0}};
    for(int r = 0; r < 3; r++) {
        for(int c = 0; c < 3; c++) {
            RTG[r][c] = RT[r][0]*G[0][c] + RT[r][1]*G[1][c] + RT[r][2]*G[2][c];
        }
    }
    double L[3][3] = {{0.0}};
    for(int r = 0; r < 3; r++) {
        for(int c = 0; c < 3; c++) {
            L[r][c] = RTG[r][0]*RT[c][0] + RTG[r][1]*RT[c][1] + RTG[r][2]*RT[c][2];
        }
    }
    loc6[0] = L[0][0]; loc6[1] = L[1][1]; loc6[2] = L[2][2];
    loc6[3] = L[0][1]; loc6[4] = L[0][2]; loc6[5] = L[1][2];
}
#endif

static bool pm_ensure_gpu_bufs(size_t n_part, size_t n_params)
{
    if(n_part > g_pm.d_pred_cap) {
        if(g_pm.d_pred) {gizmo_gpu_free_device(g_pm.d_pred); g_pm.d_pred = nullptr; g_pm.d_pred_cap = 0u;}
        const size_t new_cap = std::max(n_part, (size_t)1024u);
        g_pm.d_pred = (PmPredRec *)gizmo_gpu_alloc_device(new_cap * sizeof(PmPredRec), "ml_pm_pred");
        if(!g_pm.d_pred) {return false;}
        g_pm.d_pred_cap = new_cap;
    }
    if(n_params > g_pm.d_params_cap) {
        if(g_pm.d_params) {gizmo_gpu_free_device(g_pm.d_params); g_pm.d_params = nullptr; g_pm.d_params_cap = 0u;}
        g_pm.d_params = (double *)gizmo_gpu_alloc_device(n_params * sizeof(double), "ml_pm_par");
        if(!g_pm.d_params) {return false;}
        g_pm.d_params_cap = n_params;
    }
    if(!g_pm.d_yscale) {
        g_pm.d_yscale = (double *)gizmo_gpu_alloc_device((size_t)ML_PM_OUT_DIM * sizeof(double), "ml_pm_ysc");
        if(!g_pm.d_yscale) {return false;}
    }
    if(!g_pm.d_hist) {
        /* 5 histograms x 64 bins: [0]=a_rms, [1]=weak_rel, [2]=disp_rs, [3]=pot, [4]=tidal */
        g_pm.d_hist = (int *)gizmo_gpu_alloc_device((size_t)(5 * ML_PM_HIST_BINS) * sizeof(int), "ml_pm_hist");
        if(!g_pm.d_hist) {return false;}
    }
    if(!g_pm.d_samp) {
        g_pm.d_samp = (PmSampleRec *)gizmo_gpu_alloc_device((size_t)ML_PM_SAMPLE_CAP * sizeof(PmSampleRec), "ml_pm_samp");
        if(!g_pm.d_samp) {return false;}
    }
    return true;
}

static bool pm_check_nonperiodic_bounds_all(void)
{
#ifdef BOX_PERIODIC
#ifdef PM_PLACEHIGHRESREGION
    return (pm_nonperiodic_bounds_ok_for_ml(1) != 0);
#else
    return true;
#endif
#else
    if(pm_nonperiodic_bounds_ok_for_ml(0) == 0) {return false;}
#ifdef PM_PLACEHIGHRESREGION
    if(pm_nonperiodic_bounds_ok_for_ml(1) == 0) {return false;}
#endif
    return true;
#endif
}

static void pm_reset_all_anchors_internal(void)
{
    const int n_p = NumPart;
    if(n_p > 0) {
        if(pm_use_gpu()) {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            const Kokkos::DefaultExecutionSpace ex{};
            struct particle_data *kp = P;
            Kokkos::parallel_for("ml_pm_reset_anc", Kokkos::RangePolicy<>(ex, 0, n_p),
                KOKKOS_LAMBDA(const int i) {
                    kp[i].PM_AnchorState = 0u;
                    kp[i].PM_Disp_Anchor = {};
                });
            ex.fence("ml_pm_reset_anc_done");
        } else {
            for(int i = 0; i < n_p; i++) {
                P[i].PM_AnchorState = 0u;
                P[i].PM_Disp_Anchor = {};
            }
        }
    }
    g_pm.anchor_level      = 0;
    g_pm.cert_valid        = false;
    g_pm.cert_k_pm         = 1;
    g_pm.live_k            = 0;
    g_pm.live_wins_at_k    = 0;
    g_pm.climb_backoff     = 1;
    g_pm.sh_active         = false;
    g_pm.sh_is_climb       = false;
    g_pm.sh_k              = 0;
    g_pm.audit_pending     = false;
    g_pm.audit_eval_failed = false;
    g_pm.audit_is_shadow      = false;
    g_pm.deferred_tidal_audit = false;
}

static void pm_poll_engine1_publish(void)
{
    if(g_pm.op_id < 0 || g_pm.mode != 3) {return;}
    (void)ml_engine_dag_poll();
    int any_st_l = ml_engine_has_staged_publish() ? 1 : 0, any_st_a = 0;
    MPI_Allreduce(&any_st_l, &any_st_a, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(any_st_a) {
        long long dc = 0, rr = 0;
        ghost_exchange_topology_stamp(&dc, &rr);
        (void)ml_engine_collective_publish(MPI_COMM_WORLD, ml_engine_pack_topology_epoch(dc, rr));
    }
}

/* Acquire currently published neural weights + atomically-bound y_scale from lease.meta,
 * verifying collective rank agreement on generation via MPI_Allreduce (MIN == MAX). */
static bool pm_load_neural_params(std::vector<double> &cpar,
                                  double y_scale_out[ML_PM_OUT_DIM], uint64_t &got_gen)
{
    got_gen = 0ULL;
    for(int q = 0; q < ML_PM_OUT_DIM; q++) {y_scale_out[q] = 1.0;}
    if(g_pm.op_id < 0 || g_pm.mode != 3) {return false;}
    uint64_t loc_gen = 0ULL;
    bool loc_ok = false;
    MlModelLease lease{};
    if(ml_engine_acquire_lease(g_pm.op_id, 0, 0ULL, lease, /*host_sync_only=*/true)) {
        cpar.assign(lease.arch.n_params, 0.0);
        if(ml_engine_copy_leased_params_host(lease, cpar.data(), lease.arch.n_params)) {
            loc_gen = lease.generation;
            for(int q = 0; q < ML_PM_OUT_DIM; q++) {
                const double ys = lease.meta.in_min[ML_PM_IN_DIM + q];
                y_scale_out[q] = (std::isfinite(ys) && ys > 0.0) ? ys : 1.0;
            }
            loc_ok = (loc_gen > 0ULL);
        }
        (void)ml_engine_release_lease_raw(lease, nullptr);
    }
    unsigned long long l_val = loc_ok ? (unsigned long long)loc_gen : 0ULL;
    unsigned long long g_min = 0ULL, g_max = 0ULL;
    MPI_Allreduce(&l_val, &g_min, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&l_val, &g_max, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    if(g_min == 0ULL || g_min != g_max) {
        cpar.clear();
        got_gen = 0ULL;
        return false;
    }
    got_gen = (uint64_t)g_min;
    return true;
}

/* Evaluate predictor across all 0..NumPart-1 particles.
 * If write_to_P == true: writes directly into P[i].GravPM (+ PM_Potential + tidal_tensorpsPM).
 * If write_to_P == false: writes into g_pm.d_pred / g_pm.h_pred for FREE audit comparison.
 * Returns true iff ALL collective input/guard checks passed! */
static bool pm_evaluate_all(bool write_to_P, bool use_neural, const std::vector<double> &cpar,
                            const double y_scale[ML_PM_OUT_DIM], double dtau,
                            bool enforce_live_cert_bounds, double &disp_p99_out)
{
    disp_p99_out = 0.0;
    const int n_p = NumPart;
    const bool use_gpu = pm_use_gpu();
    const int pred_mode = g_pm.mode; /* 1=Reuse, 2=LinearJerk, 3=Neural4BPM */

    /* Step 1: Collective bulk drift + state-0 strict check + state-1 mass fraction + finite input check */
    double loc_stats[8] = {0.0}; /* m_tot, mdx[3], m_state1, n_unready, nonfin, n_state0 */
    if(n_p > 0 && use_gpu) {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        const Kokkos::DefaultExecutionSpace ex{};
        const struct particle_data *kp = P;
        double m_t = 0.0, md0 = 0.0, md1 = 0.0, md2 = 0.0, m_un = 0.0;
        long long n_un = 0, n_nf = 0, n_s0 = 0;
        Kokkos::parallel_reduce("ml_pm_pre_stats", Kokkos::RangePolicy<>(ex, 0, n_p),
            KOKKOS_LAMBDA(const int i, double &rm, double &rx, double &ry, double &rz,
                          double &rmu, long long &rnu, long long &rnf, long long &rs0) {
                const double m = (double)kp[i].Mass;
                if(!(m > 0.0)) {return;}
                rm += m;
                if(kp[i].PM_AnchorState == 0u) {rs0++; rnu++; return;}
                const double dx = (double)kp[i].PM_Disp_Anchor[0];
                const double dy = (double)kp[i].PM_Disp_Anchor[1];
                const double dz = (double)kp[i].PM_Disp_Anchor[2];
                if(!isfinite(dx) || !isfinite(dy) || !isfinite(dz) ||
                   !isfinite((double)kp[i].GravPM_Anchor[0]) || !isfinite((double)kp[i].GravPM_Anchor[1]) || !isfinite((double)kp[i].GravPM_Anchor[2]) ||
                   !isfinite((double)kp[i].GravPM_Jerk[0])   || !isfinite((double)kp[i].GravPM_Jerk[1])   || !isfinite((double)kp[i].GravPM_Jerk[2])) {
                    rnf++;
                    return;
                }
#ifdef EVALPOTENTIAL
                if(!isfinite((double)kp[i].PM_Pot_Anchor) || !isfinite((double)kp[i].PM_Pot_Rate)) {rnf++; return;}
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                for(int q = 0; q < 6; q++) {
                    if(!isfinite((double)kp[i].tidal_PM_Anchor[q]) || !isfinite((double)kp[i].tidal_PM_Rate[q])) {rnf++; return;}
                }
#endif
                rx += m * dx; ry += m * dy; rz += m * dz;
                if(kp[i].PM_AnchorState < 2u) {rmu += m; rnu++;}
            },
            Kokkos::Sum<double>(m_t), Kokkos::Sum<double>(md0), Kokkos::Sum<double>(md1),
            Kokkos::Sum<double>(md2), Kokkos::Sum<double>(m_un),
            Kokkos::Sum<long long>(n_un), Kokkos::Sum<long long>(n_nf), Kokkos::Sum<long long>(n_s0));
        loc_stats[0] = m_t; loc_stats[1] = md0; loc_stats[2] = md1; loc_stats[3] = md2;
        loc_stats[4] = m_un; loc_stats[5] = (double)n_un; loc_stats[6] = (double)n_nf; loc_stats[7] = (double)n_s0;
    } else if(n_p > 0) {
        for(int i = 0; i < n_p; i++) {
            const double m = (double)P[i].Mass;
            if(!(m > 0.0)) {continue;}
            loc_stats[0] += m;
            if(P[i].PM_AnchorState == 0u) {loc_stats[7] += 1.0; loc_stats[5] += 1.0; continue;}
            const double dx = (double)P[i].PM_Disp_Anchor[0];
            const double dy = (double)P[i].PM_Disp_Anchor[1];
            const double dz = (double)P[i].PM_Disp_Anchor[2];
            if(!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz) ||
               !std::isfinite((double)P[i].GravPM_Anchor[0]) || !std::isfinite((double)P[i].GravPM_Anchor[1]) || !std::isfinite((double)P[i].GravPM_Anchor[2]) ||
               !std::isfinite((double)P[i].GravPM_Jerk[0])   || !std::isfinite((double)P[i].GravPM_Jerk[1])   || !std::isfinite((double)P[i].GravPM_Jerk[2])) {
                loc_stats[6] += 1.0;
                continue;
            }
#ifdef EVALPOTENTIAL
            if(!std::isfinite((double)P[i].PM_Pot_Anchor) || !std::isfinite((double)P[i].PM_Pot_Rate)) {
                loc_stats[6] += 1.0;
                continue;
            }
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
            {
                bool bad_t = false;
                for(int q = 0; q < 6; q++) {
                    if(!std::isfinite((double)P[i].tidal_PM_Anchor[q]) || !std::isfinite((double)P[i].tidal_PM_Rate[q])) {bad_t = true; break;}
                }
                if(bad_t) {loc_stats[6] += 1.0; continue;}
            }
#endif
            loc_stats[1] += m * dx; loc_stats[2] += m * dy; loc_stats[3] += m * dz;
            if(P[i].PM_AnchorState < 2u) {loc_stats[4] += m; loc_stats[5] += 1.0;}
        }
    }

    double glob_stats[8] = {0.0};
    MPI_Allreduce(loc_stats, glob_stats, 8, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    const double m_tot_g    = glob_stats[0];
    const double unready_mf = (m_tot_g > 0.0) ? (glob_stats[4] / m_tot_g) : 0.0;
    g_pm.last_unready_mfrac = unready_mf;
    g_pm.last_n_unready     = (long long)llround(glob_stats[5]);
    const double dx_bulk[3] = {
        (m_tot_g > 0.0) ? (glob_stats[1] / m_tot_g) : 0.0,
        (m_tot_g > 0.0) ? (glob_stats[2] / m_tot_g) : 0.0,
        (m_tot_g > 0.0) ? (glob_stats[3] / m_tot_g) : 0.0
    };

    /* Collective allocation, nonperiodic bounds, strict state-0 check (no particle may receive zero force),
     * and state-1 unready mass-fraction guard. */
    int bad_pre = 0;
    if(glob_stats[6] > 0.5 || !std::isfinite(dtau) || dtau < 0.0) {bad_pre = 1;}
    if(glob_stats[7] > 0.5 || unready_mf > ML_PM_UNREADY_MFRAC) {
        bad_pre = 1;
        if(write_to_P) {g_pm.n_fallback_unready++;}
    }
    if(write_to_P && !pm_check_nonperiodic_bounds_all()) {bad_pre = 1; g_pm.n_fallback_bounds++;}
    if(use_gpu) {
        if(!pm_ensure_gpu_bufs((size_t)std::max(1, n_p), std::max<size_t>(1u, cpar.size()))) {bad_pre = 1;}
    } else {
        g_pm.h_pred.resize((size_t)std::max(1, n_p));
    }
    int any_bad_pre = 0;
    MPI_Allreduce(&bad_pre, &any_bad_pre, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(any_bad_pre) {return false;}

    /* Upload MLP params & y_scale if neural active on GPU */
    if(use_gpu && use_neural && !cpar.empty()) {
        const Kokkos::DefaultExecutionSpace ex{};
        Kokkos::deep_copy(ex,
            Kokkos::View<double*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_pm.d_params, cpar.size()),
            Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(cpar.data(), cpar.size()));
        Kokkos::deep_copy(ex,
            Kokkos::View<double*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_pm.d_yscale, (size_t)ML_PM_OUT_DIM),
            Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(y_scale, (size_t)ML_PM_OUT_DIM));
    }

    const double asmth0       = (double)All.Asmth[0];
    const double asmth1       = (double)All.Asmth[1];
    const double a_rms_eff    = std::max(g_pm.a_rms_anchor, 1.0e-30);
    const double sig_phi_eff  = std::max(g_pm.sig_phi_anchor, 1.0e-30);
    const double sig_t_eff    = std::max(g_pm.sig_tidal_anchor, 1.0e-30);
    const double dtau_prev_v  = (g_pm.dtau_prev > 1.0e-30) ? g_pm.dtau_prev : dtau;
    const double dxb0 = dx_bulk[0], dxb1 = dx_bulk[1], dxb2 = dx_bulk[2];
    const int do_nn = (use_neural && pred_mode == 3 && !cpar.empty()) ? 1 : 0;
    const int do_jk = (pred_mode >= 2) ? 1 : 0; /* mode 1 = reuse a0, mode 2/3 = a0 + j0*dtau (+ nn) */

    long long loc_disp_h[ML_PM_HIST_BINS] = {0};
    double loc_fnet[4] = {0.0, 0.0, 0.0, 0.0}; /* sum m*a[3], m_tot */
    long long loc_bad_out = 0;

    if(n_p > 0 && use_gpu) {
        const Kokkos::DefaultExecutionSpace ex{};
        int *d_hist_disp = g_pm.d_hist + 2 * ML_PM_HIST_BINS;
        Kokkos::parallel_for("ml_pm_zdisp", Kokkos::RangePolicy<>(ex, 0, ML_PM_HIST_BINS),
            KOKKOS_LAMBDA(const int b) {d_hist_disp[b] = 0;});
        struct particle_data *kp = P;
        PmPredRec *d_pr = g_pm.d_pred;
        const double *d_par = g_pm.d_params;
        const double *d_ysc = g_pm.d_yscale;
        double fn0 = 0.0, fn1 = 0.0, fn2 = 0.0, fm = 0.0;
        long long n_bo = 0;
        Kokkos::parallel_reduce("ml_pm_eval_gpu", Kokkos::RangePolicy<>(ex, 0, n_p),
            KOKKOS_LAMBDA(const int i, double &r0, double &r1, double &r2, double &rm, long long &rbo) {
                const double m = (double)kp[i].Mass;
                const double a0[3] = {(double)kp[i].GravPM_Anchor[0], (double)kp[i].GravPM_Anchor[1], (double)kp[i].GravPM_Anchor[2]};
                const double j0[3] = {(double)kp[i].GravPM_Jerk[0],   (double)kp[i].GravPM_Jerk[1],   (double)kp[i].GravPM_Jerk[2]};
                const int st = (int)kp[i].PM_AnchorState;
                double ap[3];
                if(st >= 2 && do_jk) {
                    ap[0] = a0[0] + j0[0] * dtau;
                    ap[1] = a0[1] + j0[1] * dtau;
                    ap[2] = a0[2] + j0[2] * dtau;
                } else if(st >= 1) {
                    ap[0] = a0[0]; ap[1] = a0[1]; ap[2] = a0[2];
                } else {
                    ap[0] = (double)kp[i].GravPM[0]; ap[1] = (double)kp[i].GravPM[1]; ap[2] = (double)kp[i].GravPM[2];
                }
#ifdef EVALPOTENTIAL
                double phip = (st >= 2 && do_jk)
                            ? ((double)kp[i].PM_Pot_Anchor + (double)kp[i].PM_Pot_Rate * dtau)
                            : ((st >= 1) ? (double)kp[i].PM_Pot_Anchor : (double)kp[i].PM_Potential);
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                double tp[6];
                if(st >= 2 && do_jk) {
                    for(int q = 0; q < 6; q++) {tp[q] = (double)kp[i].tidal_PM_Anchor[q] + (double)kp[i].tidal_PM_Rate[q] * dtau;}
                } else if(st >= 1) {
                    for(int q = 0; q < 6; q++) {tp[q] = (double)kp[i].tidal_PM_Anchor[q];}
                } else {
                    tp[0] = (double)kp[i].tidal_tensorpsPM[0][0]; tp[1] = (double)kp[i].tidal_tensorpsPM[1][1]; tp[2] = (double)kp[i].tidal_tensorpsPM[2][2];
                    tp[3] = (double)kp[i].tidal_tensorpsPM[0][1]; tp[4] = (double)kp[i].tidal_tensorpsPM[0][2]; tp[5] = (double)kp[i].tidal_tensorpsPM[1][2];
                }
#endif
                int is_hr = 0;
                const double rs_i = pm_particle_rs((int)kp[i].Type, kp[i].Pos, asmth0, asmth1, is_hr);
                const double dx_rel[3] = {
                    (double)kp[i].PM_Disp_Anchor[0] - dxb0,
                    (double)kp[i].PM_Disp_Anchor[1] - dxb1,
                    (double)kp[i].PM_Disp_Anchor[2] - dxb2
                };
                const double disp_rs = sqrt(dx_rel[0]*dx_rel[0] + dx_rel[1]*dx_rel[1] + dx_rel[2]*dx_rel[2]) / rs_i;
                if(m > 0.0) {Kokkos::atomic_inc(&d_hist_disp[pm_hist_bin(disp_rs)]);}

                if(do_nn && st >= 2) {
                    double e1[3], e2[3], e3[3], feat[ML_PM_IN_DIM];
                    const int fmode = pm_build_frame_and_features(a0, j0, dx_rel, a_rms_eff, dtau, dtau_prev_v,
                                                                  rs_i, asmth0, is_hr, (int)kp[i].Type,
                                                                  e1, e2, e3, feat);
                    double yout[ML_PM_OUT_DIM];
                    pm_eval_mlp(d_par, feat, yout);
                    double eta[ML_PM_OUT_DIM];
                    for(int q = 0; q < ML_PM_OUT_DIM; q++) {
                        eta[q] = yout[q] * d_ysc[q];
                        if(!isfinite(eta[q])) {rbo++; eta[q] = 0.0;}
                    }
                    if(fmode == 2) {
                        for(int d = 0; d < 3; d++) {
                            ap[d] += a_rms_eff * (eta[0]*e1[d] + eta[1]*e2[d] + eta[2]*e3[d]);
                        }
                    } else if(fmode == 1) {
                        for(int d = 0; d < 3; d++) {ap[d] += a_rms_eff * eta[0] * e1[d];}
                    }
#ifdef EVALPOTENTIAL
                    phip += sig_phi_eff * eta[ML_PM_POT_OFF];
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                    if(fmode == 2) {
                        double dtl[6], dtg[6];
                        for(int q = 0; q < 6; q++) {dtl[q] = eta[ML_PM_TIDAL_OFF + q];}
                        pm_tidal_rotate_local_to_global(dtl, e1, e2, e3, dtg);
                        for(int q = 0; q < 6; q++) {tp[q] += sig_t_eff * dtg[q];}
                    }
#endif
                }
                /* ALWAYS stage into scratch d_pred; validate ALL compiled float outputs before commit! (Codex P0-1, P1-2) */
                PmPredRec pr{};
                pr.a[0] = (float)ap[0]; pr.a[1] = (float)ap[1]; pr.a[2] = (float)ap[2];
                if(!isfinite(pr.a[0]) || !isfinite(pr.a[1]) || !isfinite(pr.a[2])) {rbo++;}
#ifdef EVALPOTENTIAL
                pr.phi = (float)phip;
                if(!isfinite(pr.phi)) {rbo++;}
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                for(int q = 0; q < 6; q++) {
                    pr.t[q] = (float)tp[q];
                    if(!isfinite(pr.t[q])) {rbo++;}
                }
#endif
                if(m > 0.0) {r0 += m * (double)pr.a[0]; r1 += m * (double)pr.a[1]; r2 += m * (double)pr.a[2]; rm += m;}
                d_pr[i] = pr;
            },
            Kokkos::Sum<double>(fn0), Kokkos::Sum<double>(fn1), Kokkos::Sum<double>(fn2),
            Kokkos::Sum<double>(fm), Kokkos::Sum<long long>(n_bo));
        int h_disp_i[ML_PM_HIST_BINS];
        Kokkos::deep_copy(ex,
            Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_disp_i, (size_t)ML_PM_HIST_BINS),
            Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_hist_disp, (size_t)ML_PM_HIST_BINS));
        ex.fence("ml_pm_eval_done");
        for(int b = 0; b < ML_PM_HIST_BINS; b++) {loc_disp_h[b] = (long long)h_disp_i[b];}
        loc_fnet[0] = fn0; loc_fnet[1] = fn1; loc_fnet[2] = fn2; loc_fnet[3] = fm;
        loc_bad_out = n_bo;
    } else if(n_p > 0) {
        for(int i = 0; i < n_p; i++) {
            const double m = (double)P[i].Mass;
            const double a0[3] = {(double)P[i].GravPM_Anchor[0], (double)P[i].GravPM_Anchor[1], (double)P[i].GravPM_Anchor[2]};
            const double j0[3] = {(double)P[i].GravPM_Jerk[0],   (double)P[i].GravPM_Jerk[1],   (double)P[i].GravPM_Jerk[2]};
            const int st = (int)P[i].PM_AnchorState;
            double ap[3];
            if(st >= 2 && do_jk) {
                ap[0] = a0[0] + j0[0] * dtau; ap[1] = a0[1] + j0[1] * dtau; ap[2] = a0[2] + j0[2] * dtau;
            } else if(st >= 1) {
                ap[0] = a0[0]; ap[1] = a0[1]; ap[2] = a0[2];
            } else {
                ap[0] = (double)P[i].GravPM[0]; ap[1] = (double)P[i].GravPM[1]; ap[2] = (double)P[i].GravPM[2];
            }
#ifdef EVALPOTENTIAL
            double phip = (st >= 2 && do_jk)
                        ? ((double)P[i].PM_Pot_Anchor + (double)P[i].PM_Pot_Rate * dtau)
                        : ((st >= 1) ? (double)P[i].PM_Pot_Anchor : (double)P[i].PM_Potential);
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
            double tp[6];
            if(st >= 2 && do_jk) {
                for(int q = 0; q < 6; q++) {tp[q] = (double)P[i].tidal_PM_Anchor[q] + (double)P[i].tidal_PM_Rate[q] * dtau;}
            } else if(st >= 1) {
                for(int q = 0; q < 6; q++) {tp[q] = (double)P[i].tidal_PM_Anchor[q];}
            } else {
                tp[0] = (double)P[i].tidal_tensorpsPM[0][0]; tp[1] = (double)P[i].tidal_tensorpsPM[1][1]; tp[2] = (double)P[i].tidal_tensorpsPM[2][2];
                tp[3] = (double)P[i].tidal_tensorpsPM[0][1]; tp[4] = (double)P[i].tidal_tensorpsPM[0][2]; tp[5] = (double)P[i].tidal_tensorpsPM[1][2];
            }
#endif
            int is_hr = 0;
            const double rs_i = pm_particle_rs((int)P[i].Type, P[i].Pos, asmth0, asmth1, is_hr);
            const double dx_rel[3] = {
                (double)P[i].PM_Disp_Anchor[0] - dxb0,
                (double)P[i].PM_Disp_Anchor[1] - dxb1,
                (double)P[i].PM_Disp_Anchor[2] - dxb2
            };
            const double disp_rs = sqrt(dx_rel[0]*dx_rel[0] + dx_rel[1]*dx_rel[1] + dx_rel[2]*dx_rel[2]) / rs_i;
            if(m > 0.0) {loc_disp_h[pm_hist_bin(disp_rs)]++;}

            if(do_nn && st >= 2) {
                double e1[3], e2[3], e3[3], feat[ML_PM_IN_DIM];
                const int fmode = pm_build_frame_and_features(a0, j0, dx_rel, a_rms_eff, dtau, dtau_prev_v,
                                                              rs_i, asmth0, is_hr, (int)P[i].Type,
                                                              e1, e2, e3, feat);
                double yout[ML_PM_OUT_DIM];
                pm_eval_mlp(cpar.data(), feat, yout);
                double eta[ML_PM_OUT_DIM];
                for(int q = 0; q < ML_PM_OUT_DIM; q++) {
                    eta[q] = yout[q] * y_scale[q];
                    if(!std::isfinite(eta[q])) {loc_bad_out++; eta[q] = 0.0;}
                }
                if(fmode == 2) {
                    for(int d = 0; d < 3; d++) {ap[d] += a_rms_eff * (eta[0]*e1[d] + eta[1]*e2[d] + eta[2]*e3[d]);}
                } else if(fmode == 1) {
                    for(int d = 0; d < 3; d++) {ap[d] += a_rms_eff * eta[0] * e1[d];}
                }
#ifdef EVALPOTENTIAL
                phip += sig_phi_eff * eta[ML_PM_POT_OFF];
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                if(fmode == 2) {
                    double dtl[6], dtg[6];
                    for(int q = 0; q < 6; q++) {dtl[q] = eta[ML_PM_TIDAL_OFF + q];}
                    pm_tidal_rotate_local_to_global(dtl, e1, e2, e3, dtg);
                    for(int q = 0; q < 6; q++) {tp[q] += sig_t_eff * dtg[q];}
                }
#endif
            }
            /* ALWAYS stage into scratch h_pred; validate ALL compiled float outputs before commit! (Codex P0-1, P1-2) */
            PmPredRec pr{};
            pr.a[0] = (float)ap[0]; pr.a[1] = (float)ap[1]; pr.a[2] = (float)ap[2];
            if(!std::isfinite(pr.a[0]) || !std::isfinite(pr.a[1]) || !std::isfinite(pr.a[2])) {loc_bad_out++;}
#ifdef EVALPOTENTIAL
            pr.phi = (float)phip;
            if(!std::isfinite(pr.phi)) {loc_bad_out++;}
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
            for(int q = 0; q < 6; q++) {
                pr.t[q] = (float)tp[q];
                if(!std::isfinite(pr.t[q])) {loc_bad_out++;}
            }
#endif
            if(m > 0.0) {loc_fnet[0] += m * (double)pr.a[0]; loc_fnet[1] += m * (double)pr.a[1]; loc_fnet[2] += m * (double)pr.a[2]; loc_fnet[3] += m;}
            g_pm.h_pred[(size_t)i] = pr;
        }
    }

    long long glob_disp_h[ML_PM_HIST_BINS] = {0};
    MPI_Allreduce(loc_disp_h, glob_disp_h, ML_PM_HIST_BINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    disp_p99_out = pm_hist_upper_quantile(glob_disp_h, 0.99);

    long long glob_bad_out = 0;
    MPI_Allreduce(&loc_bad_out, &glob_bad_out, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(glob_bad_out > 0) {return false;}

    /* Enforce certified extrapolative OOD bounds on live skipped ticks (BEFORE touching P[]!) */
    if(enforce_live_cert_bounds) {
        const double disp_lim = std::max(1.25 * g_pm.cert_disp_p99_max, 1.0e-3);
        const double dtau_lim = std::max(1.10 * g_pm.cert_dtau_max, 1.0e-30);
        if(disp_p99_out > disp_lim || dtau > dtau_lim) {
            g_pm.n_fallback_ood++;
            return false;
        }
    }

    /* Exact operator-specific net-force projection on scratch: ONLY single-mesh (!PM_PLACEHIGHRESREGION)!
     * Compute projected values in double and re-check finite float representation collectively before commit! */
#ifndef PM_PLACEHIGHRESREGION
    {
        double glob_fnet[4] = {0.0, 0.0, 0.0, 0.0};
        MPI_Allreduce(loc_fnet, glob_fnet, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if(glob_fnet[3] > 0.0) {
            const double c0 = glob_fnet[0] / glob_fnet[3];
            const double c1 = glob_fnet[1] / glob_fnet[3];
            const double c2 = glob_fnet[2] / glob_fnet[3];
            long long loc_proj_bad = (!std::isfinite(c0) || !std::isfinite(c1) || !std::isfinite(c2)) ? 1 : 0;
            if(loc_proj_bad == 0 && n_p > 0 && use_gpu) {
                const Kokkos::DefaultExecutionSpace ex{};
                PmPredRec *d_pr = g_pm.d_pred;
                long long nb = 0;
                Kokkos::parallel_reduce("ml_pm_proj_buf", Kokkos::RangePolicy<>(ex, 0, n_p),
                    KOKKOS_LAMBDA(const int i, long long &rbad) {
                        const float p0 = (float)((double)d_pr[i].a[0] - c0);
                        const float p1 = (float)((double)d_pr[i].a[1] - c1);
                        const float p2 = (float)((double)d_pr[i].a[2] - c2);
                        if(!isfinite(p0) || !isfinite(p1) || !isfinite(p2)) {rbad++; return;}
                        d_pr[i].a[0] = p0; d_pr[i].a[1] = p1; d_pr[i].a[2] = p2;
                    }, Kokkos::Sum<long long>(nb));
                ex.fence("ml_pm_proj_done");
                loc_proj_bad = nb;
            } else if(loc_proj_bad == 0 && n_p > 0) {
                for(int i = 0; i < n_p; i++) {
                    const float p0 = (float)((double)g_pm.h_pred[(size_t)i].a[0] - c0);
                    const float p1 = (float)((double)g_pm.h_pred[(size_t)i].a[1] - c1);
                    const float p2 = (float)((double)g_pm.h_pred[(size_t)i].a[2] - c2);
                    if(!std::isfinite(p0) || !std::isfinite(p1) || !std::isfinite(p2)) {loc_proj_bad++; continue;}
                    g_pm.h_pred[(size_t)i].a[0] = p0; g_pm.h_pred[(size_t)i].a[1] = p1; g_pm.h_pred[(size_t)i].a[2] = p2;
                }
            }
            long long glob_proj_bad = 0;
            MPI_Allreduce(&loc_proj_bad, &glob_proj_bad, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            if(glob_proj_bad > 0) {return false;}
        }
    }
#endif

    /* Commit staged scratch prediction to P[] ONLY after every collective guard & projection succeeded! */
    if(write_to_P && n_p > 0) {
        if(use_gpu) {
            const Kokkos::DefaultExecutionSpace ex{};
            struct particle_data *kp = P;
            const PmPredRec *d_pr = g_pm.d_pred;
            Kokkos::parallel_for("ml_pm_commit_P", Kokkos::RangePolicy<>(ex, 0, n_p),
                KOKKOS_LAMBDA(const int i) {
                    const PmPredRec pr = d_pr[i];
                    kp[i].GravPM[0] = (MyFloat)pr.a[0]; kp[i].GravPM[1] = (MyFloat)pr.a[1]; kp[i].GravPM[2] = (MyFloat)pr.a[2];
#ifdef EVALPOTENTIAL
                    kp[i].PM_Potential = (MyFloat)pr.phi;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                    kp[i].tidal_tensorpsPM[0][0] = (MyFloat)pr.t[0]; kp[i].tidal_tensorpsPM[1][1] = (MyFloat)pr.t[1]; kp[i].tidal_tensorpsPM[2][2] = (MyFloat)pr.t[2];
                    kp[i].tidal_tensorpsPM[0][1] = kp[i].tidal_tensorpsPM[1][0] = (MyFloat)pr.t[3];
                    kp[i].tidal_tensorpsPM[0][2] = kp[i].tidal_tensorpsPM[2][0] = (MyFloat)pr.t[4];
                    kp[i].tidal_tensorpsPM[1][2] = kp[i].tidal_tensorpsPM[2][1] = (MyFloat)pr.t[5];
#endif
                });
            ex.fence("ml_pm_commit_done");
        } else {
            for(int i = 0; i < n_p; i++) {
                const PmPredRec &pr = g_pm.h_pred[(size_t)i];
                P[i].GravPM[0] = (MyFloat)pr.a[0]; P[i].GravPM[1] = (MyFloat)pr.a[1]; P[i].GravPM[2] = (MyFloat)pr.a[2];
#ifdef EVALPOTENTIAL
                P[i].PM_Potential = (MyFloat)pr.phi;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                P[i].tidal_tensorpsPM[0][0] = (MyFloat)pr.t[0]; P[i].tidal_tensorpsPM[1][1] = (MyFloat)pr.t[1]; P[i].tidal_tensorpsPM[2][2] = (MyFloat)pr.t[2];
                P[i].tidal_tensorpsPM[0][1] = P[i].tidal_tensorpsPM[1][0] = (MyFloat)pr.t[3];
                P[i].tidal_tensorpsPM[0][2] = P[i].tidal_tensorpsPM[2][0] = (MyFloat)pr.t[4];
                P[i].tidal_tensorpsPM[1][2] = P[i].tidal_tensorpsPM[2][1] = (MyFloat)pr.t[5];
#endif
            }
        }
    }
    return true;
}

/* Refresh anchors from current exact native P[].GravPM (+ PM_Potential + tidal_tensorpsPM),
 * and compute global RMS scales & native net-force diagnostic. When from_saved_prebg_a==true,
 * read pre-background GravPM (and PM_Potential) from d_pred/h_pred saved prior to longrange.cc's
 * analytic non-periodic background term, while reading tidal_tensorpsPM directly from P[]. */
static void pm_refresh_anchors_from_native(double tau_now, bool from_saved_prebg_a = false)
{
    const int n_p = NumPart;
    const bool use_gpu = pm_use_gpu();
    const double dtau_anc = (g_pm.anchor_level >= 1) ? (tau_now - g_pm.anchor_tau) : 0.0;
    const bool have_dtau  = (g_pm.anchor_level >= 1 && dtau_anc > 1.0e-30);
    const double inv_dtau = have_dtau ? (1.0 / dtau_anc) : 0.0;

    double loc_rms[9] = {0.0}; /* m_tot, sum(m*a^2), sum(m*a[3]), sum(m*phi), sum(m*phi^2), sum(m*t^2), n_valid */
    if(n_p > 0 && use_gpu) {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        const Kokkos::DefaultExecutionSpace ex{};
        struct particle_data *kp = P;
        const PmPredRec *d_pr = g_pm.d_pred;
        const bool use_saved = (from_saved_prebg_a && d_pr != nullptr && g_pm.d_pred_cap >= (size_t)n_p);
        double rm = 0.0, ra2 = 0.0, rf0 = 0.0, rf1 = 0.0, rf2 = 0.0, rph = 0.0, rph2 = 0.0, rt2 = 0.0;
        Kokkos::parallel_reduce("ml_pm_anc_upd_gpu", Kokkos::RangePolicy<>(ex, 0, n_p),
            KOKKOS_LAMBDA(const int i, double &sm, double &sa2, double &sf0, double &sf1, double &sf2,
                          double &sph, double &sph2, double &st2) {
                const double m  = (double)kp[i].Mass;
                const double ax = use_saved ? (double)d_pr[i].a[0] : (double)kp[i].GravPM[0];
                const double ay = use_saved ? (double)d_pr[i].a[1] : (double)kp[i].GravPM[1];
                const double az = use_saved ? (double)d_pr[i].a[2] : (double)kp[i].GravPM[2];
                if(m > 0.0) {
                    sm += m; sa2 += m * (ax*ax + ay*ay + az*az);
                    sf0 += m * ax; sf1 += m * ay; sf2 += m * az;
#ifdef EVALPOTENTIAL
                    const double ph = use_saved ? (double)d_pr[i].phi : (double)kp[i].PM_Potential;
                    sph += m * ph; sph2 += m * ph * ph;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                    const double t0 = (double)kp[i].tidal_tensorpsPM[0][0], t1 = (double)kp[i].tidal_tensorpsPM[1][1], t2 = (double)kp[i].tidal_tensorpsPM[2][2];
                    const double t3 = (double)kp[i].tidal_tensorpsPM[0][1], t4 = (double)kp[i].tidal_tensorpsPM[0][2], t5 = (double)kp[i].tidal_tensorpsPM[1][2];
                    st2 += m * (t0*t0 + t1*t1 + t2*t2 + 2.0*(t3*t3 + t4*t4 + t5*t5));
#endif
                }
                const int st = (int)kp[i].PM_AnchorState;
                if(have_dtau && st >= 1) {
                    kp[i].GravPM_Jerk[0] = (float)((ax - (double)kp[i].GravPM_Anchor[0]) * inv_dtau);
                    kp[i].GravPM_Jerk[1] = (float)((ay - (double)kp[i].GravPM_Anchor[1]) * inv_dtau);
                    kp[i].GravPM_Jerk[2] = (float)((az - (double)kp[i].GravPM_Anchor[2]) * inv_dtau);
#ifdef EVALPOTENTIAL
                    const double ph_c = use_saved ? (double)d_pr[i].phi : (double)kp[i].PM_Potential;
                    kp[i].PM_Pot_Rate = (float)((ph_c - (double)kp[i].PM_Pot_Anchor) * inv_dtau);
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                    const double tc[6] = {
                        (double)kp[i].tidal_tensorpsPM[0][0], (double)kp[i].tidal_tensorpsPM[1][1], (double)kp[i].tidal_tensorpsPM[2][2],
                        (double)kp[i].tidal_tensorpsPM[0][1], (double)kp[i].tidal_tensorpsPM[0][2], (double)kp[i].tidal_tensorpsPM[1][2]
                    };
                    for(int q = 0; q < 6; q++) {kp[i].tidal_PM_Rate[q] = (float)((tc[q] - (double)kp[i].tidal_PM_Anchor[q]) * inv_dtau);}
#endif
                    kp[i].PM_AnchorState = 2u;
                } else {
                    kp[i].GravPM_Jerk = {};
#ifdef EVALPOTENTIAL
                    kp[i].PM_Pot_Rate = 0.0f;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                    for(int q = 0; q < 6; q++) {kp[i].tidal_PM_Rate[q] = 0.0f;}
#endif
                    kp[i].PM_AnchorState = 1u;
                }
                kp[i].GravPM_Anchor[0] = (float)ax; kp[i].GravPM_Anchor[1] = (float)ay; kp[i].GravPM_Anchor[2] = (float)az;
#ifdef EVALPOTENTIAL
                kp[i].PM_Pot_Anchor = use_saved ? d_pr[i].phi : (float)kp[i].PM_Potential;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                kp[i].tidal_PM_Anchor[0] = (float)kp[i].tidal_tensorpsPM[0][0]; kp[i].tidal_PM_Anchor[1] = (float)kp[i].tidal_tensorpsPM[1][1]; kp[i].tidal_PM_Anchor[2] = (float)kp[i].tidal_tensorpsPM[2][2];
                kp[i].tidal_PM_Anchor[3] = (float)kp[i].tidal_tensorpsPM[0][1]; kp[i].tidal_PM_Anchor[4] = (float)kp[i].tidal_tensorpsPM[0][2]; kp[i].tidal_PM_Anchor[5] = (float)kp[i].tidal_tensorpsPM[1][2];
#endif
                kp[i].PM_Disp_Anchor = {};
            },
            Kokkos::Sum<double>(rm), Kokkos::Sum<double>(ra2), Kokkos::Sum<double>(rf0),
            Kokkos::Sum<double>(rf1), Kokkos::Sum<double>(rf2), Kokkos::Sum<double>(rph),
            Kokkos::Sum<double>(rph2), Kokkos::Sum<double>(rt2));
        ex.fence("ml_pm_anc_upd_done");
        loc_rms[0] = rm; loc_rms[1] = ra2; loc_rms[2] = rf0; loc_rms[3] = rf1; loc_rms[4] = rf2;
        loc_rms[5] = rph; loc_rms[6] = rph2; loc_rms[7] = rt2;
    } else if(n_p > 0) {
        const bool use_saved = (from_saved_prebg_a && g_pm.h_pred.size() >= (size_t)n_p);
        for(int i = 0; i < n_p; i++) {
            const double m  = (double)P[i].Mass;
            const double ax = use_saved ? (double)g_pm.h_pred[(size_t)i].a[0] : (double)P[i].GravPM[0];
            const double ay = use_saved ? (double)g_pm.h_pred[(size_t)i].a[1] : (double)P[i].GravPM[1];
            const double az = use_saved ? (double)g_pm.h_pred[(size_t)i].a[2] : (double)P[i].GravPM[2];
            if(m > 0.0) {
                loc_rms[0] += m; loc_rms[1] += m * (ax*ax + ay*ay + az*az);
                loc_rms[2] += m * ax; loc_rms[3] += m * ay; loc_rms[4] += m * az;
#ifdef EVALPOTENTIAL
                const double ph = use_saved ? (double)g_pm.h_pred[(size_t)i].phi : (double)P[i].PM_Potential;
                loc_rms[5] += m * ph; loc_rms[6] += m * ph * ph;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                const double t0 = (double)P[i].tidal_tensorpsPM[0][0], t1 = (double)P[i].tidal_tensorpsPM[1][1], t2 = (double)P[i].tidal_tensorpsPM[2][2];
                const double t3 = (double)P[i].tidal_tensorpsPM[0][1], t4 = (double)P[i].tidal_tensorpsPM[0][2], t5 = (double)P[i].tidal_tensorpsPM[1][2];
                loc_rms[7] += m * (t0*t0 + t1*t1 + t2*t2 + 2.0*(t3*t3 + t4*t4 + t5*t5));
#endif
            }
            const int st = (int)P[i].PM_AnchorState;
            if(have_dtau && st >= 1) {
                P[i].GravPM_Jerk[0] = (float)((ax - (double)P[i].GravPM_Anchor[0]) * inv_dtau);
                P[i].GravPM_Jerk[1] = (float)((ay - (double)P[i].GravPM_Anchor[1]) * inv_dtau);
                P[i].GravPM_Jerk[2] = (float)((az - (double)P[i].GravPM_Anchor[2]) * inv_dtau);
#ifdef EVALPOTENTIAL
                const double ph_c = use_saved ? (double)g_pm.h_pred[(size_t)i].phi : (double)P[i].PM_Potential;
                P[i].PM_Pot_Rate = (float)((ph_c - (double)P[i].PM_Pot_Anchor) * inv_dtau);
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                const double tc[6] = {
                    (double)P[i].tidal_tensorpsPM[0][0], (double)P[i].tidal_tensorpsPM[1][1], (double)P[i].tidal_tensorpsPM[2][2],
                    (double)P[i].tidal_tensorpsPM[0][1], (double)P[i].tidal_tensorpsPM[0][2], (double)P[i].tidal_tensorpsPM[1][2]
                };
                for(int q = 0; q < 6; q++) {P[i].tidal_PM_Rate[q] = (float)((tc[q] - (double)P[i].tidal_PM_Anchor[q]) * inv_dtau);}
#endif
                P[i].PM_AnchorState = 2u;
            } else {
                P[i].GravPM_Jerk = {};
#ifdef EVALPOTENTIAL
                P[i].PM_Pot_Rate = 0.0f;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                for(int q = 0; q < 6; q++) {P[i].tidal_PM_Rate[q] = 0.0f;}
#endif
                P[i].PM_AnchorState = 1u;
            }
            P[i].GravPM_Anchor[0] = (float)ax; P[i].GravPM_Anchor[1] = (float)ay; P[i].GravPM_Anchor[2] = (float)az;
#ifdef EVALPOTENTIAL
            P[i].PM_Pot_Anchor = use_saved ? g_pm.h_pred[(size_t)i].phi : (float)P[i].PM_Potential;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
            P[i].tidal_PM_Anchor[0] = (float)P[i].tidal_tensorpsPM[0][0]; P[i].tidal_PM_Anchor[1] = (float)P[i].tidal_tensorpsPM[1][1]; P[i].tidal_PM_Anchor[2] = (float)P[i].tidal_tensorpsPM[2][2];
            P[i].tidal_PM_Anchor[3] = (float)P[i].tidal_tensorpsPM[0][1]; P[i].tidal_PM_Anchor[4] = (float)P[i].tidal_tensorpsPM[0][2]; P[i].tidal_PM_Anchor[5] = (float)P[i].tidal_tensorpsPM[1][2];
#endif
            P[i].PM_Disp_Anchor = {};
        }
    }

    double glob_rms[8] = {0.0};
    MPI_Allreduce(loc_rms, glob_rms, 8, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(glob_rms[0] > 0.0) {
        g_pm.a_rms_anchor = sqrt(std::max(0.0, glob_rms[1] / glob_rms[0]));
        const double fnet = sqrt(glob_rms[2]*glob_rms[2] + glob_rms[3]*glob_rms[3] + glob_rms[4]*glob_rms[4]);
        const double fnet_rel = (g_pm.a_rms_anchor > 1.0e-30) ? (fnet / (glob_rms[0] * g_pm.a_rms_anchor)) : 0.0;
        if(fnet_rel > g_pm.max_native_fnet) {g_pm.max_native_fnet = fnet_rel;}
#ifdef EVALPOTENTIAL
        const double mean_p = glob_rms[5] / glob_rms[0];
        g_pm.sig_phi_anchor = sqrt(std::max(0.0, glob_rms[6] / glob_rms[0] - mean_p * mean_p));
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
        g_pm.sig_tidal_anchor = sqrt(std::max(0.0, glob_rms[7] / glob_rms[0]));
#endif
    }

    g_pm.prev_anchor_tau = g_pm.anchor_tau;
    if(have_dtau) {g_pm.dtau_prev = dtau_anc;}
    g_pm.anchor_tau  = tau_now;
    g_pm.anchor_geom = pm_capture_geom_sig();
    g_pm.anchor_level = have_dtau ? 2 : 1;
}

/* Audit pre-evaluated force + potential prediction (d_pred/h_pred) against exact pre-background
 * native P[].GravPM (+ PM_Potential) across 100% of particles. When COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
 * is defined, tidal tensor audit runs synchronously after gravity_tree() in ml_pm_after_gravtree()
 * so active particles use 100% fresh P[i].tidal_tensorps (never stale pre-tree tensors). */
static bool pm_run_force_pot_audit(PmAuditMetrics &am, double &sig_tidal_out)
{
    am = PmAuditMetrics{};
    sig_tidal_out = 0.0;
    const int n_p = NumPart;
    const bool use_gpu = pm_use_gpu();

    /* Step 1: exact native RMS scales at current tick */
    double loc_nat[11] = {0.0}; /* m, a2, fn[3], fp[3], phi, phi2, t2 */
    if(n_p > 0 && use_gpu) {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        const Kokkos::DefaultExecutionSpace ex{};
        const struct particle_data *kp = P;
        const PmPredRec *d_pr = g_pm.d_pred;
        double rm = 0.0, ra2 = 0.0, rn0 = 0.0, rn1 = 0.0, rn2 = 0.0, rp0 = 0.0, rp1 = 0.0, rp2 = 0.0;
        double rph = 0.0, rph2 = 0.0, rt2 = 0.0;
        Kokkos::parallel_reduce("ml_pm_aud_rms", Kokkos::RangePolicy<>(ex, 0, n_p),
            KOKKOS_LAMBDA(const int i, double &sm, double &sa2, double &sn0, double &sn1, double &sn2,
                          double &sp0, double &sp1, double &sp2, double &sph, double &sph2, double &st2) {
                const double m = (double)kp[i].Mass;
                if(!(m > 0.0)) {return;}
                const double ax = (double)kp[i].GravPM[0], ay = (double)kp[i].GravPM[1], az = (double)kp[i].GravPM[2];
                sm += m; sa2 += m * (ax*ax + ay*ay + az*az);
                sn0 += m * ax; sn1 += m * ay; sn2 += m * az;
                sp0 += m * (double)d_pr[i].a[0]; sp1 += m * (double)d_pr[i].a[1]; sp2 += m * (double)d_pr[i].a[2];
#ifdef EVALPOTENTIAL
                const double ph = (double)kp[i].PM_Potential;
                sph += m * ph; sph2 += m * ph * ph;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                const double t0 = (double)kp[i].tidal_tensorpsPM[0][0], t1 = (double)kp[i].tidal_tensorpsPM[1][1], t2 = (double)kp[i].tidal_tensorpsPM[2][2];
                const double t3 = (double)kp[i].tidal_tensorpsPM[0][1], t4 = (double)kp[i].tidal_tensorpsPM[0][2], t5 = (double)kp[i].tidal_tensorpsPM[1][2];
                st2 += m * (t0*t0 + t1*t1 + t2*t2 + 2.0*(t3*t3 + t4*t4 + t5*t5));
#endif
            },
            Kokkos::Sum<double>(rm), Kokkos::Sum<double>(ra2), Kokkos::Sum<double>(rn0), Kokkos::Sum<double>(rn1), Kokkos::Sum<double>(rn2),
            Kokkos::Sum<double>(rp0), Kokkos::Sum<double>(rp1), Kokkos::Sum<double>(rp2),
            Kokkos::Sum<double>(rph), Kokkos::Sum<double>(rph2), Kokkos::Sum<double>(rt2));
        loc_nat[0] = rm; loc_nat[1] = ra2; loc_nat[2] = rn0; loc_nat[3] = rn1; loc_nat[4] = rn2;
        loc_nat[5] = rp0; loc_nat[6] = rp1; loc_nat[7] = rp2; loc_nat[8] = rph; loc_nat[9] = rph2; loc_nat[10] = rt2;
    } else if(n_p > 0) {
        for(int i = 0; i < n_p; i++) {
            const double m = (double)P[i].Mass;
            if(!(m > 0.0)) {continue;}
            const double ax = (double)P[i].GravPM[0], ay = (double)P[i].GravPM[1], az = (double)P[i].GravPM[2];
            loc_nat[0] += m; loc_nat[1] += m * (ax*ax + ay*ay + az*az);
            loc_nat[2] += m * ax; loc_nat[3] += m * ay; loc_nat[4] += m * az;
            loc_nat[5] += m * (double)g_pm.h_pred[(size_t)i].a[0];
            loc_nat[6] += m * (double)g_pm.h_pred[(size_t)i].a[1];
            loc_nat[7] += m * (double)g_pm.h_pred[(size_t)i].a[2];
#ifdef EVALPOTENTIAL
            const double ph = (double)P[i].PM_Potential;
            loc_nat[8] += m * ph; loc_nat[9] += m * ph * ph;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
            const double t0 = (double)P[i].tidal_tensorpsPM[0][0], t1 = (double)P[i].tidal_tensorpsPM[1][1], t2 = (double)P[i].tidal_tensorpsPM[2][2];
            const double t3 = (double)P[i].tidal_tensorpsPM[0][1], t4 = (double)P[i].tidal_tensorpsPM[0][2], t5 = (double)P[i].tidal_tensorpsPM[1][2];
            loc_nat[10] += m * (t0*t0 + t1*t1 + t2*t2 + 2.0*(t3*t3 + t4*t4 + t5*t5));
#endif
        }
    }

    double glob_nat[11] = {0.0};
    MPI_Allreduce(loc_nat, glob_nat, 11, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    const double m_tot     = glob_nat[0];
    const double a_rms     = (m_tot > 0.0) ? sqrt(std::max(0.0, glob_nat[1] / m_tot)) : 0.0;
    const double a_rms_eff = std::max(a_rms, 1.0e-30);
    const bool   zero_a    = (a_rms <= 1.0e-30);
    const double mean_p    = (m_tot > 0.0) ? (glob_nat[8] / m_tot) : 0.0;
    const double sig_phi   = (m_tot > 0.0) ? sqrt(std::max(0.0, glob_nat[9] / m_tot - mean_p * mean_p)) : 0.0;
    const double sig_p_eff = std::max(sig_phi, 1.0e-30);
    const double sig_tidal = (m_tot > 0.0) ? sqrt(std::max(0.0, glob_nat[10] / m_tot)) : 0.0;
    sig_tidal_out = sig_tidal;

    const double dfn0 = glob_nat[5] - glob_nat[2], dfn1 = glob_nat[6] - glob_nat[3], dfn2 = glob_nat[7] - glob_nat[4];
    const double net_force_drift = (m_tot > 0.0 && !zero_a)
                                 ? (sqrt(dfn0*dfn0 + dfn1*dfn1 + dfn2*dfn2) / (m_tot * a_rms_eff))
                                 : 0.0;

    /* Step 2: 100% particle error histograms (a_rms, weak_rel, pot) + exact max + work rate */
    long long loc_h[3 * ML_PM_HIST_BINS] = {0}; /* 0=a_rms, 1=weak_rel, 2=pot */
    double loc_max[2]  = {0.0, 0.0}; /* max_a, max_pot */
    double loc_work[2] = {0.0, 0.0}; /* sum m*(da.v), sum m*|a|*|v| */

    if(n_p > 0 && use_gpu) {
        const Kokkos::DefaultExecutionSpace ex{};
        int *dh0 = g_pm.d_hist + 0 * ML_PM_HIST_BINS;
        int *dh1 = g_pm.d_hist + 1 * ML_PM_HIST_BINS;
        int *dh3 = g_pm.d_hist + 3 * ML_PM_HIST_BINS;
        Kokkos::parallel_for("ml_pm_zaud", Kokkos::RangePolicy<>(ex, 0, ML_PM_HIST_BINS),
            KOKKOS_LAMBDA(const int b) {dh0[b] = 0; dh1[b] = 0; dh3[b] = 0;});
        const struct particle_data *kp = P;
        const PmPredRec *d_pr = g_pm.d_pred;
        double mx_a = 0.0, mx_p = 0.0, wk_num = 0.0, wk_den = 0.0;
        Kokkos::parallel_reduce("ml_pm_aud_eval", Kokkos::RangePolicy<>(ex, 0, n_p),
            KOKKOS_LAMBDA(const int i, double &rma, double &rmp, double &rwn, double &rwd) {
                const double m = (double)kp[i].Mass;
                if(!(m > 0.0)) {return;}
                const double ax = (double)kp[i].GravPM[0], ay = (double)kp[i].GravPM[1], az = (double)kp[i].GravPM[2];
                const double dax = (double)d_pr[i].a[0] - ax;
                const double day = (double)d_pr[i].a[1] - ay;
                const double daz = (double)d_pr[i].a[2] - az;
                const double da_n = sqrt(dax*dax + day*day + daz*daz);
                const double a_n  = sqrt(ax*ax + ay*ay + az*az);
                const double ea   = zero_a ? da_n : (da_n / a_rms_eff);
                const double wden = (a_n > 0.1 * a_rms_eff) ? a_n : (0.1 * a_rms_eff);
                const double ew   = zero_a ? da_n : (da_n / wden);
                Kokkos::atomic_inc(&dh0[pm_hist_bin(ea)]);
                Kokkos::atomic_inc(&dh1[pm_hist_bin(ew)]);
                if(ea > rma) {rma = ea;}
                const double vx = (double)kp[i].Vel[0], vy = (double)kp[i].Vel[1], vz = (double)kp[i].Vel[2];
                const double vn = sqrt(vx*vx + vy*vy + vz*vz);
                rwn += m * (dax*vx + day*vy + daz*vz);
                rwd += m * a_n * vn;
#ifdef EVALPOTENTIAL
                const double ep = fabs((double)d_pr[i].phi - (double)kp[i].PM_Potential) / sig_p_eff;
                Kokkos::atomic_inc(&dh3[pm_hist_bin(ep)]);
                if(ep > rmp) {rmp = ep;}
#endif
            },
            Kokkos::Max<double>(mx_a), Kokkos::Max<double>(mx_p),
            Kokkos::Sum<double>(wk_num), Kokkos::Sum<double>(wk_den));
        int h_tmp[4 * ML_PM_HIST_BINS];
        Kokkos::deep_copy(ex,
            Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_tmp, (size_t)(4 * ML_PM_HIST_BINS)),
            Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_pm.d_hist, (size_t)(4 * ML_PM_HIST_BINS)));
        ex.fence("ml_pm_aud_d2h");
        for(int b = 0; b < ML_PM_HIST_BINS; b++) {
            loc_h[0 * ML_PM_HIST_BINS + b] = (long long)h_tmp[0 * ML_PM_HIST_BINS + b];
            loc_h[1 * ML_PM_HIST_BINS + b] = (long long)h_tmp[1 * ML_PM_HIST_BINS + b];
            loc_h[2 * ML_PM_HIST_BINS + b] = (long long)h_tmp[3 * ML_PM_HIST_BINS + b];
        }
        loc_max[0] = mx_a; loc_max[1] = mx_p;
        loc_work[0] = wk_num; loc_work[1] = wk_den;
    } else if(n_p > 0) {
        for(int i = 0; i < n_p; i++) {
            const double m = (double)P[i].Mass;
            if(!(m > 0.0)) {continue;}
            const double ax = (double)P[i].GravPM[0], ay = (double)P[i].GravPM[1], az = (double)P[i].GravPM[2];
            const double dax = (double)g_pm.h_pred[(size_t)i].a[0] - ax;
            const double day = (double)g_pm.h_pred[(size_t)i].a[1] - ay;
            const double daz = (double)g_pm.h_pred[(size_t)i].a[2] - az;
            const double da_n = sqrt(dax*dax + day*day + daz*daz);
            const double a_n  = sqrt(ax*ax + ay*ay + az*az);
            const double ea   = zero_a ? da_n : (da_n / a_rms_eff);
            const double wden = (a_n > 0.1 * a_rms_eff) ? a_n : (0.1 * a_rms_eff);
            const double ew   = zero_a ? da_n : (da_n / wden);
            loc_h[0 * ML_PM_HIST_BINS + pm_hist_bin(ea)]++;
            loc_h[1 * ML_PM_HIST_BINS + pm_hist_bin(ew)]++;
            if(ea > loc_max[0]) {loc_max[0] = ea;}
            const double vx = (double)P[i].Vel[0], vy = (double)P[i].Vel[1], vz = (double)P[i].Vel[2];
            loc_work[0] += m * (dax*vx + day*vy + daz*vz);
            loc_work[1] += m * a_n * sqrt(vx*vx + vy*vy + vz*vz);
#ifdef EVALPOTENTIAL
            const double ep = fabs((double)g_pm.h_pred[(size_t)i].phi - (double)P[i].PM_Potential) / sig_p_eff;
            loc_h[2 * ML_PM_HIST_BINS + pm_hist_bin(ep)]++;
            if(ep > loc_max[1]) {loc_max[1] = ep;}
#endif
        }
    }

    long long glob_h[3 * ML_PM_HIST_BINS] = {0};
    double glob_max[2] = {0.0, 0.0}, glob_work[2] = {0.0, 0.0};
    MPI_Allreduce(loc_h, glob_h, 3 * ML_PM_HIST_BINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(loc_max, glob_max, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(loc_work, glob_work, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    am.p95      = pm_hist_upper_quantile(glob_h + 0 * ML_PM_HIST_BINS, 0.95);
    am.p99      = pm_hist_upper_quantile(glob_h + 0 * ML_PM_HIST_BINS, 0.99);
    am.p999     = pm_hist_upper_quantile(glob_h + 0 * ML_PM_HIST_BINS, 0.999);
    am.weak_p99 = pm_hist_upper_quantile(glob_h + 1 * ML_PM_HIST_BINS, 0.99);
    am.emax     = glob_max[0];
    am.work     = (glob_work[1] > 1.0e-30) ? (fabs(glob_work[0]) / glob_work[1]) : 0.0;
    am.fnet     = net_force_drift;
    am.pot_p95  = 0.0;
    am.tid_p95  = 0.0;

    bool pass = true;
    if(zero_a) {
        if(am.emax > 1.0e-12) {pass = false;}
    } else {
        if(!(am.p95 <= ML_PM_GATE_P95_RMS) || !(am.p99 <= ML_PM_GATE_P99_RMS) ||
           !(am.p999 <= ML_PM_GATE_P999_RMS) || !(am.emax <= ML_PM_GATE_MAX_RMS) ||
           !(am.weak_p99 <= ML_PM_GATE_WEAK_P99) ||
           !(am.work <= ML_PM_GATE_WORK) || !(am.fnet <= ML_PM_GATE_NETFORCE)) {
            pass = false;
        }
    }
#ifdef EVALPOTENTIAL
    if(sig_phi > 1.0e-30) {
        am.pot_p95 = pm_hist_upper_quantile(glob_h + 2 * ML_PM_HIST_BINS, 0.95);
        if(!(am.pot_p95 <= ML_PM_GATE_POT_P95)) {pass = false;}
    }
#endif
    return pass;
}

#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
/* Synchronized post-gravity_tree tidal audit: active particles whose tree walk just ran use
 * 100% fresh |P[i].tidal_tensorps|_F as denominator floor; inactive/skipped particles use sig_t_eff
 * (fresh PM tidal RMS) so stale pre-tree tidal tensors are NEVER read. */
static bool pm_run_synced_tidal_audit(double sig_tidal, bool use_gpu, double &tid_p95_out)
{
    tid_p95_out = 0.0;
    if(!(sig_tidal > 1.0e-30)) {return true;}
    const double sig_t_eff = sig_tidal;
    const int n_p = NumPart;
    uint64_t active_bins_mask = 0ULL;
    for(int b = 0; b < TIMEBINS && b < 64; b++) {
        if(TimeBinActive[b]) {active_bins_mask |= (1ULL << b);}
    }

#ifdef ADAPTIVE_TREEFORCE_UPDATE
    /* Exact frozen walk-candidacy mask mapped through ActiveParticleList (zero clock heuristics). */
    std::vector<unsigned char> h_walked;
    bool host_walked_ok = false;
    try {
        h_walked.assign((size_t)std::max(1, n_p), 0u);
        host_walked_ok = true;
    } catch(const std::bad_alloc &) {
        h_walked.clear();
        host_walked_ok = false;
    }
    if(host_walked_ok) {
        const int n_act_frz = (int)ActiveParticleList.size();
        for(int ii = 0; ii < n_act_frz; ii++) {
            const int idx = ActiveParticleList[ii];
            if(idx >= 0 && idx < n_p && gravity_treeforce_candidate_frozen(ii)) {
                h_walked[(size_t)idx] = 1u;
            }
        }
    }
    bool gpu_walked_ok = false;
    if(host_walked_ok && n_p > 0 && use_gpu) {
        if((size_t)n_p > g_pm.d_walked_cap) {
            if(g_pm.d_walked) {gizmo_gpu_free_device(g_pm.d_walked); g_pm.d_walked = nullptr; g_pm.d_walked_cap = 0u;}
            const size_t ncap = std::max((size_t)n_p, (size_t)1024u);
            g_pm.d_walked = (unsigned char *)gizmo_gpu_alloc_device(ncap * sizeof(unsigned char), "ml_pm_walked");
            if(g_pm.d_walked) {g_pm.d_walked_cap = ncap;}
        }
        if(g_pm.d_walked && g_pm.d_walked_cap >= (size_t)n_p) {
            const Kokkos::DefaultExecutionSpace ex_w{};
            Kokkos::deep_copy(ex_w,
                Kokkos::View<unsigned char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_pm.d_walked, (size_t)n_p),
                Kokkos::View<const unsigned char*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_walked.data(), (size_t)n_p));
            gpu_walked_ok = true;
        }
    }
    const unsigned char *d_wlk = gpu_walked_ok ? g_pm.d_walked : nullptr;
#endif

    long long loc_ht[ML_PM_HIST_BINS] = {0};
    if(n_p > 0 && use_gpu && g_pm.d_pred != nullptr && g_pm.d_pred_cap >= (size_t)n_p && g_pm.d_hist != nullptr) {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        const Kokkos::DefaultExecutionSpace ex{};
        int *dh4 = g_pm.d_hist + 4 * ML_PM_HIST_BINS;
        Kokkos::parallel_for("ml_pm_ztid", Kokkos::RangePolicy<>(ex, 0, ML_PM_HIST_BINS),
            KOKKOS_LAMBDA(const int b) {dh4[b] = 0;});
        const struct particle_data *kp = P;
        const PmPredRec *d_pr = g_pm.d_pred;
        Kokkos::parallel_for("ml_pm_aud_tid_gpu", Kokkos::RangePolicy<>(ex, 0, n_p),
            KOKKOS_LAMBDA(const int i) {
                if(!(kp[i].Mass > 0.0)) {return;}
                const double dt0 = (double)d_pr[i].t[0] - (double)kp[i].tidal_tensorpsPM[0][0];
                const double dt1 = (double)d_pr[i].t[1] - (double)kp[i].tidal_tensorpsPM[1][1];
                const double dt2 = (double)d_pr[i].t[2] - (double)kp[i].tidal_tensorpsPM[2][2];
                const double dt3 = (double)d_pr[i].t[3] - (double)kp[i].tidal_tensorpsPM[0][1];
                const double dt4 = (double)d_pr[i].t[4] - (double)kp[i].tidal_tensorpsPM[0][2];
                const double dt5 = (double)d_pr[i].t[5] - (double)kp[i].tidal_tensorpsPM[1][2];
#ifdef ADAPTIVE_TREEFORCE_UPDATE
                const bool fresh_tot = (d_wlk != nullptr && d_wlk[i] != 0u);
#else
                const int tb = (int)kp[i].TimeBin;
                const bool fresh_tot = (tb >= 0 && tb < TIMEBINS && tb < 64 && (((active_bins_mask >> tb) & 1ULL) != 0ULL));
#endif
                double t_den = sig_t_eff;
                if(fresh_tot) {
                    const double tt0 = (double)kp[i].tidal_tensorps[0][0], tt1 = (double)kp[i].tidal_tensorps[1][1], tt2 = (double)kp[i].tidal_tensorps[2][2];
                    const double tt3 = (double)kp[i].tidal_tensorps[0][1], tt4 = (double)kp[i].tidal_tensorps[0][2], tt5 = (double)kp[i].tidal_tensorps[1][2];
                    const double t_tot_f = sqrt(tt0*tt0 + tt1*tt1 + tt2*tt2 + 2.0*(tt3*tt3 + tt4*tt4 + tt5*tt5));
                    if(t_tot_f > t_den) {t_den = t_tot_f;}
                }
                const double et = sqrt(dt0*dt0 + dt1*dt1 + dt2*dt2 + 2.0*(dt3*dt3 + dt4*dt4 + dt5*dt5)) / t_den;
                Kokkos::atomic_inc(&dh4[pm_hist_bin(et)]);
            });
        int h_tmp[ML_PM_HIST_BINS];
        Kokkos::deep_copy(ex,
            Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_tmp, (size_t)ML_PM_HIST_BINS),
            Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(dh4, (size_t)ML_PM_HIST_BINS));
        ex.fence("ml_pm_aud_tid_d2h");
        for(int b = 0; b < ML_PM_HIST_BINS; b++) {loc_ht[b] = (long long)h_tmp[b];}
    } else if(n_p > 0 && g_pm.h_pred.size() >= (size_t)n_p) {
        for(int i = 0; i < n_p; i++) {
            if(!(P[i].Mass > 0.0)) {continue;}
            const double dt0 = (double)g_pm.h_pred[(size_t)i].t[0] - (double)P[i].tidal_tensorpsPM[0][0];
            const double dt1 = (double)g_pm.h_pred[(size_t)i].t[1] - (double)P[i].tidal_tensorpsPM[1][1];
            const double dt2 = (double)g_pm.h_pred[(size_t)i].t[2] - (double)P[i].tidal_tensorpsPM[2][2];
            const double dt3 = (double)g_pm.h_pred[(size_t)i].t[3] - (double)P[i].tidal_tensorpsPM[0][1];
            const double dt4 = (double)g_pm.h_pred[(size_t)i].t[4] - (double)P[i].tidal_tensorpsPM[0][2];
            const double dt5 = (double)g_pm.h_pred[(size_t)i].t[5] - (double)P[i].tidal_tensorpsPM[1][2];
#ifdef ADAPTIVE_TREEFORCE_UPDATE
            const bool fresh_tot = (host_walked_ok && h_walked[(size_t)i] != 0u);
#else
            const int tb = (int)P[i].TimeBin;
            const bool fresh_tot = (tb >= 0 && tb < TIMEBINS && tb < 64 && (((active_bins_mask >> tb) & 1ULL) != 0ULL));
#endif
            double t_den = sig_t_eff;
            if(fresh_tot) {
                const double tt0 = (double)P[i].tidal_tensorps[0][0], tt1 = (double)P[i].tidal_tensorps[1][1], tt2 = (double)P[i].tidal_tensorps[2][2];
                const double tt3 = (double)P[i].tidal_tensorps[0][1], tt4 = (double)P[i].tidal_tensorps[0][2], tt5 = (double)P[i].tidal_tensorps[1][2];
                const double t_tot_f = sqrt(tt0*tt0 + tt1*tt1 + tt2*tt2 + 2.0*(tt3*tt3 + tt4*tt4 + tt5*tt5));
                if(t_tot_f > t_den) {t_den = t_tot_f;}
            }
            const double et = sqrt(dt0*dt0 + dt1*dt1 + dt2*dt2 + 2.0*(dt3*dt3 + dt4*dt4 + dt5*dt5)) / t_den;
            loc_ht[pm_hist_bin(et)]++;
        }
    }
    long long glob_ht[ML_PM_HIST_BINS] = {0};
    MPI_Allreduce(loc_ht, glob_ht, ML_PM_HIST_BINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    tid_p95_out = pm_hist_upper_quantile(glob_ht, 0.95);
    return (tid_p95_out <= ML_PM_GATE_TIDAL_P95);
}
#endif

/* Sample live residuals on audit ticks and submit idle-GPU Engine 1 job (mode == 3) */
static void pm_capture_and_submit_training(double dtau)
{
    if(g_pm.mode != 3 || g_pm.op_id < 0 || g_pm.anchor_level < 2 || dtau <= 1.0e-30) {return;}
    const int n_p = NumPart;
    const bool use_gpu = pm_use_gpu();

    /* Bulk drift for Galilean-invariant features */
    double loc_b[4] = {0.0, 0.0, 0.0, 0.0};
    if(n_p > 0 && use_gpu) {
        const Kokkos::DefaultExecutionSpace ex{};
        const struct particle_data *kp = P;
        double rm = 0.0, rx = 0.0, ry = 0.0, rz = 0.0;
        Kokkos::parallel_reduce("ml_pm_tr_blk", Kokkos::RangePolicy<>(ex, 0, n_p),
            KOKKOS_LAMBDA(const int i, double &sm, double &sx, double &sy, double &sz) {
                const double m = (double)kp[i].Mass;
                if(m > 0.0) {
                    sm += m;
                    sx += m * (double)kp[i].PM_Disp_Anchor[0];
                    sy += m * (double)kp[i].PM_Disp_Anchor[1];
                    sz += m * (double)kp[i].PM_Disp_Anchor[2];
                }
            }, Kokkos::Sum<double>(rm), Kokkos::Sum<double>(rx), Kokkos::Sum<double>(ry), Kokkos::Sum<double>(rz));
        loc_b[0] = rm; loc_b[1] = rx; loc_b[2] = ry; loc_b[3] = rz;
    } else if(n_p > 0) {
        for(int i = 0; i < n_p; i++) {
            const double m = (double)P[i].Mass;
            if(m > 0.0) {
                loc_b[0] += m;
                loc_b[1] += m * (double)P[i].PM_Disp_Anchor[0];
                loc_b[2] += m * (double)P[i].PM_Disp_Anchor[1];
                loc_b[3] += m * (double)P[i].PM_Disp_Anchor[2];
            }
        }
    }
    double glob_b[4] = {0.0};
    MPI_Allreduce(loc_b, glob_b, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    const double dxb0 = (glob_b[0] > 0.0) ? (glob_b[1] / glob_b[0]) : 0.0;
    const double dxb1 = (glob_b[0] > 0.0) ? (glob_b[2] / glob_b[0]) : 0.0;
    const double dxb2 = (glob_b[0] > 0.0) ? (glob_b[3] / glob_b[0]) : 0.0;

    const double asmth0      = (double)All.Asmth[0];
    const double asmth1      = (double)All.Asmth[1];
    const double a_rms_eff   = std::max(g_pm.a_rms_anchor, 1.0e-30);
    const double sig_phi_eff = std::max(g_pm.sig_phi_anchor, 1.0e-30);
    const double sig_t_eff   = std::max(g_pm.sig_tidal_anchor, 1.0e-30);
    const double dtau_prev_v = (g_pm.dtau_prev > 1.0e-30) ? g_pm.dtau_prev : dtau;

    if(n_p > 0 && g_pm.train_n_rows < ML_ENGINE_MAX_SAMPLES) {
        const int stride = std::max(1, n_p / ML_PM_SAMPLE_CAP);
        const int n_pick = std::min(ML_PM_SAMPLE_CAP, (n_p + stride - 1) / stride);
        const int off    = (stride > 1) ? (int)(((uint64_t)g_pm.n_calls_total * 1315423911ULL + (uint64_t)ThisTask * 2654435761ULL) % (uint64_t)stride) : 0;
        std::vector<PmSampleRec> hsamp((size_t)n_pick);
        if(use_gpu && pm_ensure_gpu_bufs((size_t)std::max(1, n_p), 1u)) {
            const Kokkos::DefaultExecutionSpace ex{};
            const struct particle_data *kp = P;
            PmSampleRec *ds = g_pm.d_samp;
            Kokkos::parallel_for("ml_pm_tr_samp", Kokkos::RangePolicy<>(ex, 0, n_pick),
                KOKKOS_LAMBDA(const int q) {
                    PmSampleRec s{};
                    const int i = q * stride + off;
                    if(i < 0 || i >= n_p || !(kp[i].Mass > 0.0) || kp[i].PM_AnchorState < 2u) {s.valid = 0; ds[q] = s; return;}
                    const double a0[3] = {(double)kp[i].GravPM_Anchor[0], (double)kp[i].GravPM_Anchor[1], (double)kp[i].GravPM_Anchor[2]};
                    const double j0[3] = {(double)kp[i].GravPM_Jerk[0],   (double)kp[i].GravPM_Jerk[1],   (double)kp[i].GravPM_Jerk[2]};
                    int is_hr = 0;
                    const double rs_i = pm_particle_rs((int)kp[i].Type, kp[i].Pos, asmth0, asmth1, is_hr);
                    const double dx_rel[3] = {
                        (double)kp[i].PM_Disp_Anchor[0] - dxb0,
                        (double)kp[i].PM_Disp_Anchor[1] - dxb1,
                        (double)kp[i].PM_Disp_Anchor[2] - dxb2
                    };
                    s.frame_mode = pm_build_frame_and_features(a0, j0, dx_rel, a_rms_eff, dtau, dtau_prev_v,
                                                               rs_i, asmth0, is_hr, (int)kp[i].Type,
                                                               s.e1, s.e2, s.e3, s.feat);
                    /* Store target residual in s.base_a (reusing struct compactly) */
                    const double r0 = (double)kp[i].GravPM[0] - (a0[0] + j0[0] * dtau);
                    const double r1 = (double)kp[i].GravPM[1] - (a0[1] + j0[1] * dtau);
                    const double r2 = (double)kp[i].GravPM[2] - (a0[2] + j0[2] * dtau);
                    s.base_a[0] = (r0*s.e1[0] + r1*s.e1[1] + r2*s.e1[2]) / a_rms_eff;
                    s.base_a[1] = (r0*s.e2[0] + r1*s.e2[1] + r2*s.e2[2]) / a_rms_eff;
                    s.base_a[2] = (r0*s.e3[0] + r1*s.e3[1] + r2*s.e3[2]) / a_rms_eff;
                    if(s.frame_mode == 0) {s.base_a[0] = s.base_a[1] = s.base_a[2] = 0.0;}
                    else if(s.frame_mode == 1) {s.base_a[1] = s.base_a[2] = 0.0;}
#ifdef EVALPOTENTIAL
                    s.base_phi = ((double)kp[i].PM_Potential - ((double)kp[i].PM_Pot_Anchor + (double)kp[i].PM_Pot_Rate * dtau)) / sig_phi_eff;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                    if(s.frame_mode == 2) {
                        const double tg[6] = {
                            ((double)kp[i].tidal_tensorpsPM[0][0] - ((double)kp[i].tidal_PM_Anchor[0] + (double)kp[i].tidal_PM_Rate[0] * dtau)) / sig_t_eff,
                            ((double)kp[i].tidal_tensorpsPM[1][1] - ((double)kp[i].tidal_PM_Anchor[1] + (double)kp[i].tidal_PM_Rate[1] * dtau)) / sig_t_eff,
                            ((double)kp[i].tidal_tensorpsPM[2][2] - ((double)kp[i].tidal_PM_Anchor[2] + (double)kp[i].tidal_PM_Rate[2] * dtau)) / sig_t_eff,
                            ((double)kp[i].tidal_tensorpsPM[0][1] - ((double)kp[i].tidal_PM_Anchor[3] + (double)kp[i].tidal_PM_Rate[3] * dtau)) / sig_t_eff,
                            ((double)kp[i].tidal_tensorpsPM[0][2] - ((double)kp[i].tidal_PM_Anchor[4] + (double)kp[i].tidal_PM_Rate[4] * dtau)) / sig_t_eff,
                            ((double)kp[i].tidal_tensorpsPM[1][2] - ((double)kp[i].tidal_PM_Anchor[5] + (double)kp[i].tidal_PM_Rate[5] * dtau)) / sig_t_eff
                        };
                        pm_tidal_rotate_global_to_local(tg, s.e1, s.e2, s.e3, s.base_t);
                    } else {
                        for(int c = 0; c < 6; c++) {s.base_t[c] = 0.0;}
                    }
#endif
                    s.valid = 1;
                    ds[q] = s;
                });
            Kokkos::deep_copy(ex,
                Kokkos::View<PmSampleRec*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(hsamp.data(), (size_t)n_pick),
                Kokkos::View<const PmSampleRec*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(ds, (size_t)n_pick));
            ex.fence("ml_pm_tr_d2h");
        } else {
            for(int q = 0; q < n_pick; q++) {
                PmSampleRec &s = hsamp[(size_t)q];
                const int i = q * stride + off;
                if(i < 0 || i >= n_p || !(P[i].Mass > 0.0) || P[i].PM_AnchorState < 2u) {s.valid = 0; continue;}
                const double a0[3] = {(double)P[i].GravPM_Anchor[0], (double)P[i].GravPM_Anchor[1], (double)P[i].GravPM_Anchor[2]};
                const double j0[3] = {(double)P[i].GravPM_Jerk[0],   (double)P[i].GravPM_Jerk[1],   (double)P[i].GravPM_Jerk[2]};
                int is_hr = 0;
                const double rs_i = pm_particle_rs((int)P[i].Type, P[i].Pos, asmth0, asmth1, is_hr);
                const double dx_rel[3] = {
                    (double)P[i].PM_Disp_Anchor[0] - dxb0,
                    (double)P[i].PM_Disp_Anchor[1] - dxb1,
                    (double)P[i].PM_Disp_Anchor[2] - dxb2
                };
                s.frame_mode = pm_build_frame_and_features(a0, j0, dx_rel, a_rms_eff, dtau, dtau_prev_v,
                                                           rs_i, asmth0, is_hr, (int)P[i].Type,
                                                           s.e1, s.e2, s.e3, s.feat);
                const double r0 = (double)P[i].GravPM[0] - (a0[0] + j0[0] * dtau);
                const double r1 = (double)P[i].GravPM[1] - (a0[1] + j0[1] * dtau);
                const double r2 = (double)P[i].GravPM[2] - (a0[2] + j0[2] * dtau);
                s.base_a[0] = (r0*s.e1[0] + r1*s.e1[1] + r2*s.e1[2]) / a_rms_eff;
                s.base_a[1] = (r0*s.e2[0] + r1*s.e2[1] + r2*s.e2[2]) / a_rms_eff;
                s.base_a[2] = (r0*s.e3[0] + r1*s.e3[1] + r2*s.e3[2]) / a_rms_eff;
                if(s.frame_mode == 0) {s.base_a[0] = s.base_a[1] = s.base_a[2] = 0.0;}
                else if(s.frame_mode == 1) {s.base_a[1] = s.base_a[2] = 0.0;}
#ifdef EVALPOTENTIAL
                s.base_phi = ((double)P[i].PM_Potential - ((double)P[i].PM_Pot_Anchor + (double)P[i].PM_Pot_Rate * dtau)) / sig_phi_eff;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                if(s.frame_mode == 2) {
                    const double tg[6] = {
                        ((double)P[i].tidal_tensorpsPM[0][0] - ((double)P[i].tidal_PM_Anchor[0] + (double)P[i].tidal_PM_Rate[0] * dtau)) / sig_t_eff,
                        ((double)P[i].tidal_tensorpsPM[1][1] - ((double)P[i].tidal_PM_Anchor[1] + (double)P[i].tidal_PM_Rate[1] * dtau)) / sig_t_eff,
                        ((double)P[i].tidal_tensorpsPM[2][2] - ((double)P[i].tidal_PM_Anchor[2] + (double)P[i].tidal_PM_Rate[2] * dtau)) / sig_t_eff,
                        ((double)P[i].tidal_tensorpsPM[0][1] - ((double)P[i].tidal_PM_Anchor[3] + (double)P[i].tidal_PM_Rate[3] * dtau)) / sig_t_eff,
                        ((double)P[i].tidal_tensorpsPM[0][2] - ((double)P[i].tidal_PM_Anchor[4] + (double)P[i].tidal_PM_Rate[4] * dtau)) / sig_t_eff,
                        ((double)P[i].tidal_tensorpsPM[1][2] - ((double)P[i].tidal_PM_Anchor[5] + (double)P[i].tidal_PM_Rate[5] * dtau)) / sig_t_eff
                    };
                    pm_tidal_rotate_global_to_local(tg, s.e1, s.e2, s.e3, s.base_t);
                } else {
                    for(int c = 0; c < 6; c++) {s.base_t[c] = 0.0;}
                }
#endif
                s.valid = 1;
            }
        }
        for(const PmSampleRec &s : hsamp) {
            if(!s.valid || g_pm.train_n_rows >= ML_ENGINE_MAX_SAMPLES) {continue;}
            double tgt[ML_PM_OUT_DIM];
            tgt[0] = s.base_a[0]; tgt[1] = s.base_a[1]; tgt[2] = s.base_a[2];
#ifdef EVALPOTENTIAL
            tgt[ML_PM_POT_OFF] = s.base_phi;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
            for(int c = 0; c < 6; c++) {tgt[ML_PM_TIDAL_OFF + c] = s.base_t[c];}
#endif
            bool ok_f = true;
            for(int d = 0; d < ML_PM_IN_DIM; d++) {if(!std::isfinite(s.feat[d])) {ok_f = false; break;}}
            for(int d = 0; d < ML_PM_OUT_DIM; d++) {if(!std::isfinite(tgt[d]) || fabs(tgt[d]) > 10.0) {ok_f = false; break;}}
            if(!ok_f) {continue;}
            for(int d = 0; d < ML_PM_IN_DIM; d++) {g_pm.train_rows.push_back(s.feat[d]);}
            for(int d = 0; d < ML_PM_OUT_DIM; d++) {g_pm.train_rows.push_back(tgt[d]);}
            g_pm.train_rows.push_back(1.0);
            g_pm.train_n_rows++;
        }
    }

    int glob_tr = 0;
    MPI_Allreduce(&g_pm.train_n_rows, &glob_tr, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    int busy = 0;
    if(ThisTask == 0) {
        MlDagSlotStatus st{};
        if(ml_engine_dag_get_slot_status(g_pm.op_id, 0, st) && ml_dag_slot_has_pending_work(st)) {busy = 1;}
    }
    MPI_Bcast(&busy, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(!busy && glob_tr >= 512) {
        int n_ranks = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &n_ranks);
        const int loc_d = (int)g_pm.train_rows.size();
        std::vector<int> rcnt, rdisp;
        if(ThisTask == 0) {rcnt.assign((size_t)n_ranks, 0); rdisp.assign((size_t)n_ranks, 0);}
        MPI_Gather(&loc_d, 1, MPI_INT, ThisTask == 0 ? rcnt.data() : nullptr, 1, MPI_INT, 0, MPI_COMM_WORLD);
        int tot_d = 0;
        if(ThisTask == 0) {for(int rk = 0; rk < n_ranks; rk++) {rdisp[(size_t)rk] = tot_d; tot_d += rcnt[(size_t)rk];}}
        std::vector<double> all_tr;
        if(ThisTask == 0) {all_tr.resize((size_t)std::max(1, tot_d), 0.0);}
        MPI_Gatherv(g_pm.train_rows.empty() ? nullptr : g_pm.train_rows.data(), loc_d, MPI_DOUBLE,
                    ThisTask == 0 ? all_tr.data() : nullptr,
                    ThisTask == 0 ? rcnt.data() : nullptr,
                    ThisTask == 0 ? rdisp.data() : nullptr, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        double ysc[ML_PM_OUT_DIM];
        for(int q = 0; q < ML_PM_OUT_DIM; q++) {ysc[q] = 1.0;}
        int sub_ok = 0;
        if(ThisTask == 0) {
            const int n_all = std::min((int)ML_ENGINE_MAX_SAMPLES, tot_d / ML_PM_REC_STRIDE);
            if(n_all >= 512) {
                double ysq[ML_PM_OUT_DIM] = {0.0};
                for(int s = 0; s < n_all; s++) {
                    const double *r = &all_tr[(size_t)s * (size_t)ML_PM_REC_STRIDE];
                    for(int q = 0; q < ML_PM_OUT_DIM; q++) {ysq[q] += r[ML_PM_IN_DIM + q] * r[ML_PM_IN_DIM + q];}
                }
                bool scale_shifted = (g_pm.train_sub == 0);
                for(int q = 0; q < ML_PM_OUT_DIM; q++) {
                    ysc[q] = std::max(1.0e-5, sqrt(ysq[q] / (double)n_all));
                    if(g_pm.last_sub_y_scale[q] > 0.0 &&
                       fabs(ysc[q] - g_pm.last_sub_y_scale[q]) > 0.20 * g_pm.last_sub_y_scale[q]) {
                        scale_shifted = true;
                    }
                }
                for(int s = 0; s < n_all; s++) {
                    double *r = &all_tr[(size_t)s * (size_t)ML_PM_REC_STRIDE];
                    for(int q = 0; q < ML_PM_OUT_DIM; q++) {r[ML_PM_IN_DIM + q] /= ysc[q];}
                }
                std::vector<uint64_t> skeys((size_t)n_all);
                for(int q = 0; q < n_all; q++) {skeys[(size_t)q] = (uint64_t)q + 1ULL;}
                if(ml_engine_stage_samples_host(g_pm.op_id, 0, all_tr.data(), skeys.data(), nullptr, n_all, false)) {
                    long long dc = 0, rr = 0;
                    ghost_exchange_topology_stamp(&dc, &rr);
                    MlDagRequest req{};
                    req.topology_epoch = ml_engine_pack_topology_epoch(dc, rr);
                    req.split_seed     = 0x4b9000ULL + (uint64_t)g_pm.train_sub;
                    req.total_steps    = 128;
                    req.quantum_steps  = 16;
                    req.priority       = 4.0;
                    req.warm_start     = (!scale_shifted && g_pm.train_sub > 0) ? 1 : 0;
                    req.local_only     = 0;
                    req.meta.valid     = 1;
                    for(int d = 0; d < ML_PM_IN_DIM; d++) {req.meta.in_min[d] = -2.0; req.meta.in_max[d] = 2.0;}
                    /* Carry exact y_scale atomically with the published generation inside req.meta! */
                    for(int q = 0; q < ML_PM_OUT_DIM; q++) {req.meta.in_min[ML_PM_IN_DIM + q] = ysc[q];}
                    if(ml_engine_dag_submit(g_pm.op_id, 0, req) != 0ULL) {sub_ok = 1;}
                }
            }
        }
        MPI_Bcast(&sub_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(ysc, ML_PM_OUT_DIM, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if(sub_ok) {
            for(int q = 0; q < ML_PM_OUT_DIM; q++) {g_pm.last_sub_y_scale[q] = ysc[q];}
            g_pm.train_sub++;
            g_pm.train_rows.clear();
            g_pm.train_n_rows = 0;
        }
    }
}

/* Helper: complete audit state transition + optional anchor refresh (called either immediately
 * in ml_pm_after_native() when tidal tensor is not compiled, or synchronously in ml_pm_after_gravtree()
 * right after gravity_tree() completes so tidal_tensorps is 100% fresh). */
static void pm_finish_audit_transition(const PmAuditMetrics &am, bool pass, bool is_shadow,
                                       double tau_now, const PmMeshGeomSig &cur_geom,
                                       bool from_saved_prebg_a)
{
    g_pm.last_aud_p95      = am.p95;
    g_pm.last_aud_p99      = am.p99;
    g_pm.last_aud_p999     = am.p999;
    g_pm.last_aud_weak_p99 = am.weak_p99;
    g_pm.last_aud_max      = am.emax;
    g_pm.last_aud_work     = am.work;
    g_pm.last_aud_fnet     = am.fnet;
    g_pm.last_aud_pot_p95  = am.pot_p95;
    g_pm.last_aud_tid_p95  = am.tid_p95;
    if(pass) {g_pm.n_audit_pass++;} else {g_pm.n_audit_fail++;}

    const bool approaching_gate =
        (am.p95 > 0.5 * ML_PM_GATE_P95_RMS) || (am.p99 > 0.5 * ML_PM_GATE_P99_RMS) ||
        (am.p999 > 0.5 * ML_PM_GATE_P999_RMS) || (am.emax > 0.5 * ML_PM_GATE_MAX_RMS) ||
        (am.weak_p99 > 0.5 * ML_PM_GATE_WEAK_P99) || (am.work > 0.5 * ML_PM_GATE_WORK) ||
        (am.fnet > 0.5 * ML_PM_GATE_NETFORCE) || (am.pot_p95 > 0.5 * ML_PM_GATE_POT_P95) ||
        (am.tid_p95 > 0.5 * ML_PM_GATE_TIDAL_P95);

    if(is_shadow) {
        g_pm.n_shadow_audits++;
        g_pm.sh_k++;
        if(g_pm.audit_dtau > g_pm.sh_dtau_max)         {g_pm.sh_dtau_max = g_pm.audit_dtau;}
        if(g_pm.audit_disp_p99 > g_pm.sh_disp_p99_max) {g_pm.sh_disp_p99_max = g_pm.audit_disp_p99;}
        if(!pass) {g_pm.sh_all_pass = false;}

        if(!g_pm.sh_all_pass || g_pm.sh_k >= g_pm.sh_target_k) {
            if(g_pm.sh_all_pass && g_pm.sh_k >= g_pm.sh_target_k) {
                g_pm.cert_valid        = true;
                g_pm.cert_k_pm         = g_pm.sh_target_k;
                g_pm.cert_gen          = g_pm.sh_gen;
                g_pm.cert_params       = g_pm.sh_params;
                g_pm.cert_geom         = cur_geom;
                g_pm.cert_dtau_max     = g_pm.sh_dtau_max;
                g_pm.cert_disp_p99_max = g_pm.sh_disp_p99_max;
                for(int q = 0; q < ML_PM_OUT_DIM; q++) {g_pm.cert_y_scale[q] = g_pm.sh_y_scale[q];}
                g_pm.live_k         = 0;
                g_pm.live_wins_at_k = 0;
                g_pm.climb_backoff  = 1;
                if(ThisTask == 0) {
                    printf("ML_PM_PREDICTOR CERT_PASS: mode=%d K_pm=%d gen=%llu p95=%.4f p99=%.4f p999=%.4f weak_p99=%.4f max=%.4f work=%.4f fnet=%.4f pot=%.4f tid=%.4f disp_p99=%.4e\n",
                           g_pm.mode, g_pm.cert_k_pm, (unsigned long long)g_pm.cert_gen,
                           am.p95, am.p99, am.p999, am.weak_p99, am.emax, am.work, am.fnet, am.pot_p95, am.tid_p95, g_pm.cert_disp_p99_max);
                    fflush(stdout);
                }
            } else {
                if(ThisTask == 0) {
                    printf("ML_PM_PREDICTOR SHADOW_FAIL: mode=%d K_cand=%d tick=%d/%d gen=%llu p95=%.4f p99=%.4f p999=%.4f weak_p99=%.4f max=%.4f work=%.4f fnet=%.4f pot=%.4f tid=%.4f\n",
                           g_pm.mode, g_pm.sh_target_k, g_pm.sh_k, g_pm.sh_target_k,
                           (unsigned long long)g_pm.sh_gen, am.p95, am.p99, am.p999, am.weak_p99, am.emax, am.work, am.fnet, am.pot_p95, am.tid_p95);
                    fflush(stdout);
                }
                if(g_pm.sh_is_climb && g_pm.cert_valid) {
                    g_pm.live_wins_at_k = 0;
                    g_pm.climb_backoff  = std::min(32, g_pm.climb_backoff * 2);
                }
                if(!g_pm.cert_valid) {g_pm.cooldown_calls = 4;}
            }
            g_pm.sh_active   = false;
            g_pm.sh_is_climb = false;
            g_pm.sh_k        = 0;
            pm_refresh_anchors_from_native(tau_now, from_saved_prebg_a);
        }
    } else {
        g_pm.n_window_audits++;
        g_pm.live_k = 0;
        if(pass) {
            g_pm.live_wins_at_k++;
            pm_refresh_anchors_from_native(tau_now, from_saved_prebg_a);
            uint64_t lat_gen = 0ULL;
            std::vector<double> tmp_p;
            double tmp_y[ML_PM_OUT_DIM];
            const bool has_lat = pm_load_neural_params(tmp_p, tmp_y, lat_gen);
            const int min_wins_climb = (g_pm.cert_k_pm >= 8) ? std::max(2, g_pm.climb_backoff) : g_pm.climb_backoff;
            const bool want_climb    = (g_pm.live_wins_at_k >= min_wins_climb && g_pm.cert_k_pm < ML_PM_MAX_K && g_pm.cooldown_calls <= 0);
            const bool new_gen_ready = (g_pm.mode == 3 && has_lat && lat_gen != g_pm.cert_gen &&
                                        (g_pm.cert_gen == 0ULL || want_climb || approaching_gate));
            if(new_gen_ready || want_climb) {
                g_pm.sh_active       = true;
                g_pm.sh_is_climb     = want_climb;
                g_pm.sh_target_k     = want_climb ? std::min(ML_PM_MAX_K, g_pm.cert_k_pm * 2) : g_pm.cert_k_pm;
                g_pm.sh_k            = 0;
                g_pm.sh_all_pass     = true;
                if(has_lat) {
                    g_pm.sh_gen    = lat_gen;
                    g_pm.sh_params = tmp_p;
                    for(int q = 0; q < ML_PM_OUT_DIM; q++) {g_pm.sh_y_scale[q] = tmp_y[q];}
                } else {
                    g_pm.sh_gen    = g_pm.cert_gen;
                    g_pm.sh_params = g_pm.cert_params;
                    for(int q = 0; q < ML_PM_OUT_DIM; q++) {g_pm.sh_y_scale[q] = g_pm.cert_y_scale[q];}
                }
                g_pm.sh_dtau_max     = 0.0;
                g_pm.sh_disp_p99_max = 0.0;
            }
        } else {
            if(ThisTask == 0) {
                printf("ML_PM_PREDICTOR WINDOW_AUDIT_FAIL: mode=%d K_pm=%d gen=%llu p95=%.4f p99=%.4f p999=%.4f weak_p99=%.4f max=%.4f work=%.4f fnet=%.4f pot=%.4f tid=%.4f -> step-down\n",
                       g_pm.mode, g_pm.cert_k_pm, (unsigned long long)g_pm.cert_gen,
                       am.p95, am.p99, am.p999, am.weak_p99, am.emax, am.work, am.fnet, am.pot_p95, am.tid_p95);
                fflush(stdout);
            }
            const int next_k = (g_pm.cert_k_pm > 2) ? (g_pm.cert_k_pm / 2) : 1;
            g_pm.cert_valid      = false;
            g_pm.cert_k_pm       = next_k;
            g_pm.live_wins_at_k  = 0;
            g_pm.climb_backoff   = std::min(32, g_pm.climb_backoff * 2);
            g_pm.cooldown_calls  = (next_k <= 1) ? 4 : 0;
            pm_refresh_anchors_from_native(tau_now, from_saved_prebg_a);
            if(next_k >= 2) {
                g_pm.sh_active       = true;
                g_pm.sh_is_climb     = false;
                g_pm.sh_target_k     = next_k;
                g_pm.sh_k            = 0;
                g_pm.sh_all_pass     = true;
                g_pm.sh_gen          = g_pm.cert_gen;
                g_pm.sh_params       = g_pm.cert_params;
                for(int q = 0; q < ML_PM_OUT_DIM; q++) {g_pm.sh_y_scale[q] = g_pm.cert_y_scale[q];}
                g_pm.sh_dtau_max     = 0.0;
                g_pm.sh_disp_p99_max = 0.0;
            }
        }
    }
}

} /* anonymous namespace */

bool ml_pm_init(void)
{
    if(g_pm.inited) {return true;}
    g_pm.inited = true;
    g_pm.mode   = g_ml_pm_mode_param;
    for(int q = 0; q < ML_PM_OUT_DIM; q++) {
        g_pm.cert_y_scale[q] = 1.0;
        g_pm.sh_y_scale[q]   = 1.0;
        g_pm.last_sub_y_scale[q] = 1.0;
    }
    if(ThisTask == 0 && g_pm.mode != 0) {
        printf("ML_PM_PREDICTOR init: mode=%d out_dim=%d(pot=%d,tidal=%d) sizeof(particle_data)=%zu\n",
               g_pm.mode, ML_PM_OUT_DIM, ML_PM_POT_HEADS, ML_PM_TIDAL_HEADS, sizeof(struct particle_data));
        fflush(stdout);
    }
    if(g_pm.mode != 3) {return true;}

    MlOperatorSpec sp{};
    std::snprintf(sp.name, sizeof(sp.name), "%s", "pm_longrange");
    sp.n_slots = 1;
    sp.sample_stride = ML_PM_REC_STRIDE;
    sp.topology_invariant = 1;
    sp.arch.in_dim          = ML_PM_IN_DIM;
    sp.arch.raw_out_dim     = ML_PM_OUT_DIM;
    sp.arch.val_target_dim  = ML_PM_OUT_DIM;
    sp.arch.grad_target_dim = 0;
    sp.arch.n_layers        = 3;
    sp.arch.head_kind       = ML_HEAD_VECTOR;
    sp.arch.layers[0] = {ML_LAYER_DENSE, ML_PM_IN_DIM, ML_PM_H_DIM,   ML_ACT_TANH,   0u, 0u, 0u, 0u};
    sp.arch.layers[1] = {ML_LAYER_DENSE, ML_PM_H_DIM,  ML_PM_H_DIM,   ML_ACT_TANH,   0u, 0u, 0u, 0u};
    sp.arch.layers[2] = {ML_LAYER_DENSE, ML_PM_H_DIM,  ML_PM_OUT_DIM, ML_ACT_LINEAR, 0u, 0u, 0u, 0u};
    sp.loss.loss_kind   = ML_LOSS_HUBER_ABS;
    sp.loss.huber_delta = 0.50;
    sp.loss.rel_floor   = 0.1;
    sp.loss.val_weight  = 1.0;
    sp.loss.grad_weight = 0.0;
    sp.opt.opt_kind     = ML_OPT_ADAM;
    sp.opt.lr           = 3.0e-3;
    sp.opt.weight_decay = 1.0e-5;
    sp.opt.grad_clip    = 5.0;
    /* Coarse non-divergence Engine-1 pre-gate; exact full-window interior shadow audits certify live deployment! */
    sp.gate.tol_med               = 2.00;
    sp.gate.tol_p95               = 6.00;
    sp.gate.tol_max               = 20.00;
    sp.gate.min_samples_per_param = 0.05;
    sp.gate.ood_pad_frac          = 0.25;
    g_pm.op_id = ml_engine_register_operator(sp, false);
    if(g_pm.op_id >= 0) {
        (void)ml_engine_set_slot_owner(g_pm.op_id, 0, 0);
    }
    return (g_pm.op_id >= 0);
}

void ml_pm_reset_anchors_after_init(void)
{
    g_pm.mode = g_ml_pm_mode_param;
    /* Always reset PM_AnchorState = 0 after init()/restart() across ALL RestartFlags (Rev 13 §3) */
    pm_reset_all_anchors_internal();
    if(ThisTask == 0 && g_pm.mode == 4) {
        printf("ML_PM_PREDICTOR idle probe: mode=4 sizeof(particle_data)=%zu (anchors reset, never skips)\n",
               sizeof(struct particle_data));
        fflush(stdout);
    }
}

static bool g_pm_native_only_override = false;

void ml_pm_set_native_only_override(bool force_native)
{
    g_pm_native_only_override = force_native;
}

void ml_pm_note_split_inherited(long long count)
{
    g_pm.n_split_inherited += count;
}

bool ml_pm_before_native(void)
{
    if(g_ml_pm_mode_param == 0 || g_ml_pm_mode_param == 4 || g_pm_native_only_override) {return false;}
    if(!g_pm.inited) {(void)ml_pm_init();}
    const auto t0 = std::chrono::steady_clock::now();
    g_pm.n_calls_total++;
    g_pm.audit_pending        = false;
    g_pm.audit_eval_failed    = false;
    g_pm.audit_is_shadow      = false;
    g_pm.deferred_tidal_audit = false;

    pm_poll_engine1_publish();

    if(g_pm.anchor_level < 2) {
        g_pm.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return false;
    }

    const double tau_now = pm_current_tau();
    const double dtau    = tau_now - g_pm.anchor_tau;
    const PmMeshGeomSig cur_geom = pm_capture_geom_sig();
    if(cur_geom != g_pm.anchor_geom || dtau <= 0.0) {
        g_pm.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return false;
    }

    /* Check collectively if a new Engine 1 generation published */
    uint64_t latest_gen = 0ULL;
    std::vector<double> cpar_latest;
    double ysc_latest[ML_PM_OUT_DIM];
    const bool have_latest_nn = pm_load_neural_params(cpar_latest, ysc_latest, latest_gen);

    /* Case A: Active full-window interior shadow certification (k = 1..sh_target_k) */
    if(g_pm.sh_active) {
        const bool use_nn = (g_pm.sh_gen != 0ULL && !g_pm.sh_params.empty());
        if(g_pm.sh_gen != 0ULL && g_pm.sh_params.empty()) {
            g_pm.sh_active   = false;
            g_pm.sh_all_pass = false;
            g_pm.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return false;
        }
        double disp_p99 = 0.0;
        const bool eval_ok = pm_evaluate_all(/*write_to_P=*/false, use_nn, g_pm.sh_params, g_pm.sh_y_scale, dtau,
                                             /*enforce_live_cert_bounds=*/false, disp_p99);
        g_pm.audit_pending     = eval_ok;
        g_pm.audit_eval_failed = !eval_ok;
        g_pm.audit_is_shadow   = true;
        g_pm.audit_dtau        = dtau;
        g_pm.audit_disp_p99    = disp_p99;
        if(!eval_ok) {g_pm.sh_all_pass = false;}
        g_pm.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return false;
    }

    /* Case B: Certified live deployment using immutable pinned (cert_gen, cert_params, cert_y_scale) */
    if(g_pm.cert_valid && g_pm.cert_k_pm >= 2 && cur_geom == g_pm.cert_geom &&
       (g_pm.cert_gen == 0ULL || !g_pm.cert_params.empty())) {
        const bool need_nn = (g_pm.cert_gen != 0ULL);
        if(g_pm.live_k < g_pm.cert_k_pm - 1) {
            double disp_p99 = 0.0;
            const bool skip_ok = pm_evaluate_all(/*write_to_P=*/true, need_nn, g_pm.cert_params, g_pm.cert_y_scale, dtau,
                                                 /*enforce_live_cert_bounds=*/true, disp_p99);
            if(skip_ok) {
                g_pm.live_k++;
                g_pm.n_live_skips++;
                g_pm.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return true;
            }
            /* Consistent recovery: invalidate certificate and require fresh shadow recertification at stepped-down K */
            const int next_k = (g_pm.cert_k_pm > 2) ? (g_pm.cert_k_pm / 2) : 1;
            g_pm.live_k         = 0;
            g_pm.live_wins_at_k = 0;
            g_pm.cert_valid     = false;
            g_pm.cert_k_pm      = next_k;
            g_pm.cooldown_calls = (next_k <= 1) ? 4 : 0;
            if(next_k >= 2) {
                g_pm.sh_active       = true;
                g_pm.sh_is_climb     = false;
                g_pm.sh_target_k     = next_k;
                g_pm.sh_k            = 0;
                g_pm.sh_all_pass     = true;
                g_pm.sh_gen          = g_pm.cert_gen;
                g_pm.sh_params       = g_pm.cert_params;
                for(int q = 0; q < ML_PM_OUT_DIM; q++) {g_pm.sh_y_scale[q] = g_pm.cert_y_scale[q];}
                g_pm.sh_dtau_max     = 0.0;
                g_pm.sh_disp_p99_max = 0.0;
            }
        } else {
            double disp_p99 = 0.0;
            const bool eval_ok = pm_evaluate_all(/*write_to_P=*/false, need_nn, g_pm.cert_params, g_pm.cert_y_scale, dtau,
                                                 /*enforce_live_cert_bounds=*/false, disp_p99);
            g_pm.audit_pending     = eval_ok;
            g_pm.audit_eval_failed = !eval_ok;
            g_pm.audit_is_shadow   = false;
            g_pm.audit_dtau        = dtau;
            g_pm.audit_disp_p99    = disp_p99;
        }
    } else if(g_pm.cooldown_calls <= 0) {
        g_pm.cert_valid      = false;
        g_pm.sh_active       = true;
        g_pm.sh_is_climb     = false;
        g_pm.sh_target_k     = 2;
        g_pm.sh_k            = 0;
        g_pm.sh_all_pass     = true;
        g_pm.sh_gen          = have_latest_nn ? latest_gen : 0ULL;
        g_pm.sh_params       = have_latest_nn ? cpar_latest : std::vector<double>{};
        for(int q = 0; q < ML_PM_OUT_DIM; q++) {g_pm.sh_y_scale[q] = have_latest_nn ? ysc_latest[q] : 1.0;}
        g_pm.sh_dtau_max     = 0.0;
        g_pm.sh_disp_p99_max = 0.0;
        double disp_p99 = 0.0;
        const bool eval_ok = pm_evaluate_all(/*write_to_P=*/false, have_latest_nn, g_pm.sh_params, g_pm.sh_y_scale, dtau,
                                             /*enforce_live_cert_bounds=*/false, disp_p99);
        g_pm.audit_pending     = eval_ok;
        g_pm.audit_eval_failed = !eval_ok;
        g_pm.audit_is_shadow   = true;
        g_pm.audit_dtau        = dtau;
        g_pm.audit_disp_p99    = disp_p99;
        if(!eval_ok) {g_pm.sh_all_pass = false;}
    }

    g_pm.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return false;
}

void ml_pm_after_native(void)
{
    if(g_ml_pm_mode_param == 0 || g_ml_pm_mode_param == 4) {return;}
    const auto t0 = std::chrono::steady_clock::now();
    g_pm.n_native_calls++;
    const double tau_now = pm_current_tau();
    const PmMeshGeomSig cur_geom = pm_capture_geom_sig();

    /* Detect native mesh geometry/kernel rebuild (pm_init_regionsize) -> invalidate anchors & cert (Codex R13 P1-3) */
    if(g_pm.anchor_level >= 1 && cur_geom != g_pm.anchor_geom) {
        g_pm.n_geom_resets++;
        pm_reset_all_anchors_internal();
        pm_refresh_anchors_from_native(tau_now);
        g_pm.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }

    if(g_pm.cooldown_calls > 0) {g_pm.cooldown_calls--;}

    /* Run FREE 100% audit if predictor was pre-evaluated before native PM */
    if(g_pm.audit_pending) {
        PmAuditMetrics am{};
        double sig_tidal = 0.0;
        const bool pass_fp = pm_run_force_pot_audit(am, sig_tidal);

        const bool approaching_fp =
            (am.p95 > 0.5 * ML_PM_GATE_P95_RMS) || (am.p99 > 0.5 * ML_PM_GATE_P99_RMS) ||
            (am.p999 > 0.5 * ML_PM_GATE_P999_RMS) || (am.emax > 0.5 * ML_PM_GATE_MAX_RMS) ||
            (am.weak_p99 > 0.5 * ML_PM_GATE_WEAK_P99) || (am.work > 0.5 * ML_PM_GATE_WORK) ||
            (am.fnet > 0.5 * ML_PM_GATE_NETFORCE) || (am.pot_p95 > 0.5 * ML_PM_GATE_POT_P95);

        /* Collect pre-background training residuals on audit ticks */
        if(!g_pm.cert_valid || g_pm.cert_gen == 0ULL || g_pm.cert_k_pm < ML_PM_MAX_K ||
           !pass_fp || approaching_fp || g_pm.last_aud_tid_p95 > 0.5 * ML_PM_GATE_TIDAL_P95) {
            pm_capture_and_submit_training(g_pm.audit_dtau);
        }

#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
        /* Snapshot exact pre-background GravPM (+ PM_Potential) into d_pred/h_pred scratch (leaving
         * d_pred[i].t intact) and defer tidal audit + anchor refresh to ml_pm_after_gravtree() right
         * after gravity_tree() completes so P[i].tidal_tensorps is 100% synchronized and fresh! */
        const int n_p = NumPart;
        const bool use_gpu = pm_use_gpu();
        if(n_p > 0 && use_gpu && g_pm.d_pred != nullptr && g_pm.d_pred_cap >= (size_t)n_p) {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            const Kokkos::DefaultExecutionSpace ex{};
            const struct particle_data *kp = P;
            PmPredRec *d_pr = g_pm.d_pred;
            Kokkos::parallel_for("ml_pm_save_prebg", Kokkos::RangePolicy<>(ex, 0, n_p),
                KOKKOS_LAMBDA(const int i) {
                    d_pr[i].a[0] = (float)kp[i].GravPM[0];
                    d_pr[i].a[1] = (float)kp[i].GravPM[1];
                    d_pr[i].a[2] = (float)kp[i].GravPM[2];
#ifdef EVALPOTENTIAL
                    d_pr[i].phi  = (float)kp[i].PM_Potential;
#endif
                });
            ex.fence("ml_pm_save_prebg_done");
        } else if(n_p > 0 && g_pm.h_pred.size() >= (size_t)n_p) {
            for(int i = 0; i < n_p; i++) {
                g_pm.h_pred[(size_t)i].a[0] = (float)P[i].GravPM[0];
                g_pm.h_pred[(size_t)i].a[1] = (float)P[i].GravPM[1];
                g_pm.h_pred[(size_t)i].a[2] = (float)P[i].GravPM[2];
#ifdef EVALPOTENTIAL
                g_pm.h_pred[(size_t)i].phi  = (float)P[i].PM_Potential;
#endif
            }
        }
        g_pm.deferred_tidal_audit = true;
        g_pm.deferred_pass_fp     = pass_fp;
        g_pm.deferred_is_shadow   = g_pm.audit_is_shadow;
        g_pm.deferred_use_gpu     = use_gpu;
        g_pm.deferred_n_p         = n_p;
        g_pm.deferred_tau         = tau_now;
        g_pm.deferred_sig_tidal   = sig_tidal;
        g_pm.deferred_geom        = cur_geom;
        g_pm.deferred_am          = am;
#else
        pm_finish_audit_transition(am, pass_fp, g_pm.audit_is_shadow, tau_now, cur_geom, false);
#endif
    } else if(g_pm.audit_eval_failed) {
        g_pm.n_audit_fail++;
        if(g_pm.audit_is_shadow) {
            if(g_pm.sh_is_climb && g_pm.cert_valid) {
                g_pm.live_wins_at_k = 0;
                g_pm.climb_backoff  = std::min(32, g_pm.climb_backoff * 2);
            }
            g_pm.sh_active   = false;
            g_pm.sh_is_climb = false;
            g_pm.sh_k        = 0;
            g_pm.sh_all_pass = false;
            if(!g_pm.cert_valid) {g_pm.cooldown_calls = 4;}
        } else {
            g_pm.live_k          = 0;
            g_pm.live_wins_at_k  = 0;
            g_pm.cert_valid      = false;
            g_pm.cert_k_pm       = (g_pm.cert_k_pm > 2) ? (g_pm.cert_k_pm / 2) : 1;
            g_pm.cooldown_calls  = 4;
        }
        pm_refresh_anchors_from_native(tau_now);
    } else {
        /* Plain native anchor acquisition call */
        pm_refresh_anchors_from_native(tau_now);
    }

    g_pm.audit_pending     = false;
    g_pm.audit_eval_failed = false;
    g_pm.audit_is_shadow   = false;
    g_pm.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void ml_pm_after_gravtree(void)
{
    if(g_ml_pm_mode_param == 0 || g_ml_pm_mode_param == 4 || !g_pm.deferred_tidal_audit) {return;}
    const auto t0 = std::chrono::steady_clock::now();
    g_pm.deferred_tidal_audit = false;
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
    PmAuditMetrics am = g_pm.deferred_am;
    int loc_match = (NumPart == g_pm.deferred_n_p && pm_capture_geom_sig() == g_pm.deferred_geom) ? 1 : 0;
    int all_match = 0;
    MPI_Allreduce(&loc_match, &all_match, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(all_match) {
        const bool pass_tid = pm_run_synced_tidal_audit(g_pm.deferred_sig_tidal, g_pm.deferred_use_gpu, am.tid_p95);
        const bool pass_all = g_pm.deferred_pass_fp && pass_tid;
        pm_finish_audit_transition(am, pass_all, g_pm.deferred_is_shadow,
                                   g_pm.deferred_tau, g_pm.deferred_geom,
                                   /*from_saved_prebg_a=*/true);
    } else {
        pm_reset_all_anchors_internal();
    }
#endif
    g_pm.overhead_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void ml_pm_finalize(void)
{
    if(!g_pm.inited) {return;}
    if(g_pm.d_pred)   {gizmo_gpu_free_device(g_pm.d_pred);   g_pm.d_pred   = nullptr; g_pm.d_pred_cap   = 0u;}
    if(g_pm.d_params) {gizmo_gpu_free_device(g_pm.d_params); g_pm.d_params = nullptr; g_pm.d_params_cap = 0u;}
    if(g_pm.d_yscale) {gizmo_gpu_free_device(g_pm.d_yscale); g_pm.d_yscale = nullptr;}
    if(g_pm.d_hist)   {gizmo_gpu_free_device(g_pm.d_hist);   g_pm.d_hist   = nullptr;}
    if(g_pm.d_samp)   {gizmo_gpu_free_device(g_pm.d_samp);   g_pm.d_samp   = nullptr;}
#ifdef ADAPTIVE_TREEFORCE_UPDATE
    if(g_pm.d_walked) {gizmo_gpu_free_device(g_pm.d_walked); g_pm.d_walked = nullptr; g_pm.d_walked_cap = 0u;}
#endif

    double max_oh_ms = 0.0;
    long long tot_split = 0;
    MPI_Reduce(&g_pm.overhead_ms_tot, &max_oh_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&g_pm.n_split_inherited, &tot_split, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if(ThisTask == 0 && g_pm.mode != 0) {
        printf("ML_PM_PREDICTOR summary: mode=%d sizeof(P)=%zu calls=%lld native=%lld live_skips=%lld "
               "cert_k=%d cert_gen=%llu sh_aud=%lld win_aud=%lld pass=%lld fail=%lld "
               "geom_rst=%lld split_inh=%lld fb(bnd=%lld,unr=%lld,ood=%lld) "
               "last_unr=(%lld,%.2e) max_nat_fnet=%.3e last_aud(p95=%.4f,p99=%.4f,p999=%.4f,wp99=%.4f,max=%.4f,wk=%.4f,fn=%.4f,pot=%.4f,tid=%.4f) maxrank_oh=%.2f ms\n",
               g_pm.mode, sizeof(struct particle_data), g_pm.n_calls_total, g_pm.n_native_calls,
               g_pm.n_live_skips, g_pm.cert_k_pm, (unsigned long long)g_pm.cert_gen,
               g_pm.n_shadow_audits, g_pm.n_window_audits, g_pm.n_audit_pass, g_pm.n_audit_fail,
               g_pm.n_geom_resets, tot_split, g_pm.n_fallback_bounds, g_pm.n_fallback_unready,
               g_pm.n_fallback_ood, g_pm.last_n_unready, g_pm.last_unready_mfrac,
               g_pm.max_native_fnet, g_pm.last_aud_p95, g_pm.last_aud_p99, g_pm.last_aud_p999,
               g_pm.last_aud_weak_p99, g_pm.last_aud_max, g_pm.last_aud_work, g_pm.last_aud_fnet,
               g_pm.last_aud_pot_p95, g_pm.last_aud_tid_p95, max_oh_ms);
        fflush(stdout);
    }
    g_pm.inited = false;
}

#else /* !PMGRID */

bool ml_pm_init(void)
{
    if(g_ml_pm_mode_param != 0 && ThisTask == 0) {
        printf("WARNING: MLPmMode=%d requested, but PMGRID is not compiled; PM predictor disabled.\n", g_ml_pm_mode_param);
        fflush(stdout);
    }
    return true;
}
void ml_pm_reset_anchors_after_init(void) {}
void ml_pm_set_native_only_override(bool force_native) {(void)force_native;}
void ml_pm_note_split_inherited(long long) {}
void ml_pm_finalize(void) {}

#endif /* PMGRID */
#endif /* ML_NEURAL_POTENTIAL */
