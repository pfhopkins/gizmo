#ifndef GIZMO_ML_STANDALONE_TEST
#include <mpi.h>
#include <Kokkos_Core.hpp>
#include "../declarations/gpu_all_mirror.h"
#endif
#include "../declarations/allvars.h"
#include "../core/proto.h"

#ifdef ML_NEURAL_POTENTIAL

#include "ml_neural_pot_rollout.h"
#include "ml_engine_schema_dag.h"
#ifndef GIZMO_ML_STANDALONE_TEST
#include "../core/predict_functions.h"
#endif

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <vector>

namespace ml_neural_pot {

namespace {

struct RolloutWorkspace {
    size_t   cap       = 0;
    double  *d_xin     = nullptr; /* 3 * cap */
    double  *d_aout    = nullptr; /* 3 * cap */
    uint8_t *d_ood     = nullptr; /* cap */
    std::vector<double>  h_xin;
    std::vector<double>  h_aout;
    std::vector<uint8_t> h_ood;

    bool ensure(size_t n) {
        if(n == 0) {return true;}
        if(n > cap) {
            release();
            const size_t nc = std::max<size_t>(n, 1024u);
            d_xin  = (double *)gizmo_gpu_alloc_device(3u * nc * sizeof(double), "ml_npot_xin");
            d_aout = d_xin ? (double *)gizmo_gpu_alloc_device(3u * nc * sizeof(double), "ml_npot_aout") : nullptr;
            d_ood  = d_aout ? (uint8_t *)gizmo_gpu_alloc_device(nc * sizeof(uint8_t), "ml_npot_ood") : nullptr;
            if(!d_xin || !d_aout || !d_ood) {
                release();
                return false;
            }
            cap = nc;
        }
        try {
            if(h_xin.size() < 3u * n)  {h_xin.resize(3u * n);}
            if(h_aout.size() < 3u * n) {h_aout.resize(3u * n);}
            if(h_ood.size() < n)       {h_ood.resize(n);}
        } catch(...) {
            return false;
        }
        return true;
    }

    void release(void) {
        if(d_xin)  {gizmo_gpu_free_device(d_xin);  d_xin  = nullptr;}
        if(d_aout) {gizmo_gpu_free_device(d_aout); d_aout = nullptr;}
        if(d_ood)  {gizmo_gpu_free_device(d_ood);  d_ood  = nullptr;}
        cap = 0;
        h_xin.clear();
        h_aout.clear();
        h_ood.clear();
    }
};

static RolloutWorkspace g_ws{};

static inline void wrap_periodic_pos(double pos[3], bool periodic, double box_size)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    (void)periodic;
    (void)box_size;
    Vec3<MyDouble> pw{(MyDouble)pos[0], (MyDouble)pos[1], (MyDouble)pos[2]};
    (void)box_wrap_position_to_primary_image(pw);
    pos[0] = (double)pw[0];
    pos[1] = (double)pw[1];
    pos[2] = (double)pw[2];
#else
    if(!periodic || !(box_size > 0.0)) {return;}
    for(int d = 0; d < 3; ++d) {
        double p = pos[d];
        while(p < 0.0)       {p += box_size;}
        while(p >= box_size) {p -= box_size;}
        pos[d] = p;
    }
#endif
}

/* Wrap a carried particle state (pos, vel) to the primary image, applying GIZMO's native
 * BOX_SHEARING Shearing_Box_Vel_Offset for every x-boundary fold (matching core/predict.cc). */
static inline void wrap_particle_pos_and_vel(double pos[3], double vel[3], bool periodic, double box_size)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    (void)periodic;
    (void)box_size;
    Vec3<MyDouble> pw{(MyDouble)pos[0], (MyDouble)pos[1], (MyDouble)pos[2]};
    const struct box_wrap_x_folds folds = box_wrap_position_to_primary_image(pw);
    pos[0] = (double)pw[0];
    pos[1] = (double)pw[1];
    pos[2] = (double)pw[2];
#ifdef BOX_SHEARING
    for(int f = 0; f < folds.up_from_below; ++f) {
        vel[BOX_SHEARING_PHI_COORDINATE] -= (double)Shearing_Box_Vel_Offset;
    }
    for(int f = 0; f < folds.down_from_above; ++f) {
        vel[BOX_SHEARING_PHI_COORDINATE] += (double)Shearing_Box_Vel_Offset;
    }
#else
    (void)folds;
    (void)vel;
#endif
#else
    (void)vel;
    wrap_periodic_pos(pos, periodic, box_size);
#endif
}

static inline void min_image_disp(const double pos[3], const double ref[3], double disp[3])
{
    double dx = pos[0] - ref[0];
    double dy = pos[1] - ref[1];
    double dz = pos[2] - ref[2];
    NEAREST_XYZ(dx, dy, dz, -1);
    disp[0] = dx; disp[1] = dy; disp[2] = dz;
}

struct EvalLatencyEma {
    uint64_t gen   = 0ULL;
    double   ms    = 0.0;
    bool     valid = false;
};

constexpr int kLatBuckets = 16;
static EvalLatencyEma g_eval_lat_bkt[kLatBuckets]{};
static uint64_t       g_pre_defer_cnt = 0ULL;

static inline int batch_size_bucket(int n_loc)
{
    int b = 0;
    unsigned int u = (n_loc > 1) ? (unsigned int)n_loc : 1u;
    while(u >= 4u && b < (kLatBuckets - 1)) {u >>= 2u; ++b;}
    return b;
}

static inline void eval_frame_origin_at_ti(const RolloutConfig &cfg, int64_t ti, double x0_out[3])
{
    double dt_d = 0.0;
    if(!cfg.box_shearing && ti != cfg.ti_start && cfg.hooks.get_drift_factor != nullptr &&
       (cfg.frame.v0[0] != 0.0 || cfg.frame.v0[1] != 0.0 || cfg.frame.v0[2] != 0.0)) {
        dt_d = cfg.hooks.get_drift_factor(cfg.hooks.user_ctx, -1, cfg.ti_start, ti);
        if(!std::isfinite(dt_d)) {dt_d = 0.0;}
    }
    x0_out[0] = cfg.frame.x0[0] + cfg.frame.v0[0] * dt_d;
    x0_out[1] = cfg.frame.x0[1] + cfg.frame.v0[1] * dt_d;
    x0_out[2] = cfg.frame.x0[2] + cfg.frame.v0[2] * dt_d;
    wrap_periodic_pos(x0_out, cfg.periodic, cfg.BoxSize);
}

static bool eval_neural_accel_batch(const RolloutConfig &cfg,
                                    const double x0_ref[3],
                                    const double *px, const double *py, const double *pz,
                                    int n_loc,
                                    double *ax_out, double *ay_out, double *az_out,
                                    uint64_t &ood_cnt, uint64_t &nonfin_cnt,
                                    double *out_ev_ms = nullptr)
{
    if(n_loc <= 0) {
        if(out_ev_ms) {*out_ev_ms = 0.0;}
        return true;
    }
    if(!cfg.pot_lease || !cfg.frame.valid || !(cfg.frame.r0 > 0.0) || !(cfg.frame.a0 > 0.0)) {
        nonfin_cnt += (uint64_t)n_loc;
        return false;
    }
    const double t_ev0  = MPI_Wtime();
    const double inv_r0 = 1.0 / cfg.frame.r0;
    const double a0     = cfg.frame.a0;
    for(int i = 0; i < n_loc; ++i) {
        const double pos[3] = {px[i], py[i], pz[i]};
        double disp[3];
        min_image_disp(pos, x0_ref, disp);
        g_ws.h_xin[3u * (size_t)i + 0u] = disp[0] * inv_r0;
        g_ws.h_xin[3u * (size_t)i + 1u] = disp[1] * inv_r0;
        g_ws.h_xin[3u * (size_t)i + 2u] = disp[2] * inv_r0;
    }
    if(!gizmo_gpu_copy_to_device_staged(g_ws.d_xin, g_ws.h_xin.data(), 3u * (size_t)n_loc * sizeof(double))) {
        nonfin_cnt += (uint64_t)n_loc;
        return false;
    }
    if(!ml_schema_dag::eval_potential_batch_device(*cfg.pot_lease,
                                                   g_ws.d_xin, nullptr, g_ws.d_aout, g_ws.d_ood,
                                                   static_cast<uint64_t>(n_loc),
                                                   cfg.ood_pad_frac, nullptr)) {
        nonfin_cnt += (uint64_t)n_loc;
        return false;
    }
    Kokkos::DefaultExecutionSpace().fence("ml_npot_eval_done");
    if(!gizmo_gpu_copy_from_device_staged(g_ws.h_aout.data(), g_ws.d_aout, 3u * (size_t)n_loc * sizeof(double)) ||
       !gizmo_gpu_copy_from_device_staged(g_ws.h_ood.data(),  g_ws.d_ood,  (size_t)n_loc * sizeof(uint8_t))) {
        nonfin_cnt += (uint64_t)n_loc;
        return false;
    }
    const double ev_ms = (MPI_Wtime() - t_ev0) * 1000.0;
    if(ev_ms >= 0.0 && std::isfinite(ev_ms)) {
        const double meas_ms = std::max(0.005, ev_ms);
        if(out_ev_ms) {*out_ev_ms = meas_ms;}
        const int nb = batch_size_bucket(n_loc);
        EvalLatencyEma &slot = g_eval_lat_bkt[nb];
        if(!slot.valid || slot.gen != cfg.frame.generation) {
            slot.gen   = cfg.frame.generation;
            slot.ms    = meas_ms;
            slot.valid = true;
        } else {
            slot.ms = 0.80 * slot.ms + 0.20 * meas_ms;
        }
    } else if(out_ev_ms) {
        *out_ev_ms = 0.0;
    }
    bool all_ok = true;
    for(int i = 0; i < n_loc; ++i) {
        if(g_ws.h_ood[(size_t)i] == 0u) {
            ood_cnt++;
            all_ok = false;
            continue;
        }
        const double ax = a0 * g_ws.h_aout[3u * (size_t)i + 0u];
        const double ay = a0 * g_ws.h_aout[3u * (size_t)i + 1u];
        const double az = a0 * g_ws.h_aout[3u * (size_t)i + 2u];
        if(!std::isfinite(ax) || !std::isfinite(ay) || !std::isfinite(az)) {
            nonfin_cnt++;
            all_ok = false;
            continue;
        }
        ax_out[i] = ax;
        ay_out[i] = ay;
        az_out[i] = az;
    }
    return all_ok;
}

struct JerkScratch {
    std::vector<double> xp, yp, zp, xm, ym, zm;
    std::vector<double> apx, apy, apz, amx, amy, amz;
    std::vector<double> dt_eps;
    void reserve(size_t n) {
        xp.resize(n); yp.resize(n); zp.resize(n);
        xm.resize(n); ym.resize(n); zm.resize(n);
        apx.resize(n); apy.resize(n); apz.resize(n);
        amx.resize(n); amy.resize(n); amz.resize(n);
        dt_eps.resize(n, 0.0);
    }
};

static bool eval_neural_jerk_subset(const RolloutConfig &cfg,
                                    const double x0_ref[3],
                                    const std::vector<int> &h_idx,
                                    const double *px, const double *py, const double *pz,
                                    const double *vx, const double *vy, const double *vz,
                                    JerkScratch &sc,
                                    double *jx_out, double *jy_out, double *jz_out,
                                    uint64_t &ood_cnt, uint64_t &nonfin_cnt)
{
    const int nh = (int)h_idx.size();
    if(nh <= 0) {return true;}
    const double eps_r = 1.0e-4 * cfg.frame.r0;
    const double v0x = cfg.box_shearing ? 0.0 : cfg.frame.v0[0];
    const double v0y = cfg.box_shearing ? 0.0 : cfg.frame.v0[1];
    const double v0z = cfg.box_shearing ? 0.0 : cfg.frame.v0[2];
    for(int k = 0; k < nh; ++k) {
        const int i = h_idx[(size_t)k];
        /* Co-moving relative velocity v_rel = v - v0 gives exact Galilean-invariant jerk. */
        const double rvx = vx[i] - v0x;
        const double rvy = vy[i] - v0y;
        const double rvz = vz[i] - v0z;
        const double vn  = std::sqrt(rvx * rvx + rvy * rvy + rvz * rvz);
        const double dte = (vn > 1.0e-30) ? (eps_r / vn) : 0.0;
        sc.dt_eps[(size_t)k] = dte;
        double pp[3] = {px[i] + dte * rvx, py[i] + dte * rvy, pz[i] + dte * rvz};
        double pm[3] = {px[i] - dte * rvx, py[i] - dte * rvy, pz[i] - dte * rvz};
        wrap_periodic_pos(pp, cfg.periodic, cfg.BoxSize);
        wrap_periodic_pos(pm, cfg.periodic, cfg.BoxSize);
        sc.xp[(size_t)k] = pp[0]; sc.yp[(size_t)k] = pp[1]; sc.zp[(size_t)k] = pp[2];
        sc.xm[(size_t)k] = pm[0]; sc.ym[(size_t)k] = pm[1]; sc.zm[(size_t)k] = pm[2];
    }
    if(!eval_neural_accel_batch(cfg, x0_ref, sc.xp.data(), sc.yp.data(), sc.zp.data(), nh,
                                sc.apx.data(), sc.apy.data(), sc.apz.data(), ood_cnt, nonfin_cnt) ||
       !eval_neural_accel_batch(cfg, x0_ref, sc.xm.data(), sc.ym.data(), sc.zm.data(), nh,
                                sc.amx.data(), sc.amy.data(), sc.amz.data(), ood_cnt, nonfin_cnt)) {
        return false;
    }
    for(int k = 0; k < nh; ++k) {
        const int i = h_idx[(size_t)k];
        const double dte = sc.dt_eps[(size_t)k];
        if(dte > 0.0) {
            const double inv2dt = 0.5 / dte;
            jx_out[i] = (sc.apx[(size_t)k] - sc.amx[(size_t)k]) * inv2dt;
            jy_out[i] = (sc.apy[(size_t)k] - sc.amy[(size_t)k]) * inv2dt;
            jz_out[i] = (sc.apz[(size_t)k] - sc.amz[(size_t)k]) * inv2dt;
        } else {
            jx_out[i] = jy_out[i] = jz_out[i] = 0.0;
        }
    }
    return true;
}

static inline bool is_hermite_particle(const RolloutConfig &cfg, const RolloutInput &in, int i)
{
    return cfg.hermite_active && in.hermite_elig != nullptr && in.hermite_elig[i] != 0u;
}

static inline bool is_binary_superstep_particle(const RolloutConfig &cfg, const RolloutInput &in, int i)
{
    return cfg.single_star_binary && in.super_timestep_flag != nullptr && in.super_timestep_flag[i] >= 2u;
}

/* Closed-form 2x2 algebraic inverse of the shearing-sheet Boris closing kick:
 * solves v_roll = v_pre + dtk_m * (a_grav + a_cor(v_pre, a_grav + a_ng, dt_full)) + dv_ng
 * for given (a_grav, a_ng, dt_full) matching core/accel.cc:shearing_sheet_coriolis_boris. */
static inline bool invert_boris_closing_kick(const double v_roll[3], const double a_grav[3],
                                             const double a_ng[3], const double dv_ng[3],
                                             double dtk_m, double dt_full,
                                             int phi_coord, double omega, double v_pre_out[3])
{
    const int ph = (phi_coord == 2) ? 2 : 1;
    const int zc = 3 - ph;
    v_pre_out[zc] = v_roll[zc] - dtk_m * a_grav[zc] - dv_ng[zc];
    const double a_tot_x  = a_grav[0]  + a_ng[0];
    const double a_tot_ph = a_grav[ph] + a_ng[ph];
    if(!(dt_full > 0.0)) {
        const double k = 2.0 * omega * dtk_m;
        const double wx = v_roll[0]  - dtk_m * a_grav[0]  - dv_ng[0];
        const double wp = v_roll[ph] - dtk_m * a_grav[ph] - dv_ng[ph];
        const double det = 1.0 + k * k;
        v_pre_out[0]  = (wx - k * wp) / det;
        v_pre_out[ph] = (k * wx + wp) / det;
        return std::isfinite(v_pre_out[0]) && std::isfinite(v_pre_out[ph]) && std::isfinite(v_pre_out[zc]);
    }
    const double t = omega * dt_full;
    const double denom = 1.0 + t * t;
    const double s = (2.0 * t) / denom;
    const double alpha = (t * t) / denom;
    const double beta  = t / denom;
    const double bx = dtk_m * (a_grav[0]  + beta * a_tot_ph - alpha * a_tot_x)  + dv_ng[0];
    const double bp = dtk_m * (a_grav[ph] - beta * a_tot_x  - alpha * a_tot_ph) + dv_ng[ph];
    const double wx = v_roll[0]  - bx;
    const double wp = v_roll[ph] - bp;
    const double k  = dtk_m / dt_full;
    const double c  = 1.0 - k * s * t;
    const double d  = k * s;
    const double det = c * c + d * d;
    if(!(det > 1.0e-30) || !std::isfinite(det)) {return false;}
    v_pre_out[0]  = (c * wx - d * wp) / det;
    v_pre_out[ph] = (d * wx + c * wp) / det;
    return std::isfinite(v_pre_out[0]) && std::isfinite(v_pre_out[ph]) && std::isfinite(v_pre_out[zc]);
}

} /* anonymous namespace */

void release_workspace(void)
{
    g_ws.release();
    for(int b = 0; b < kLatBuckets; ++b) {g_eval_lat_bkt[b] = EvalLatencyEma{};}
    g_pre_defer_cnt = 0ULL;
}

bool execute_neural_pot_rollout_collective(const RolloutConfig &cfg,
                                           const RolloutInput &in,
                                           RolloutOutput &out,
                                           RolloutDiag &diag,
                                           MPI_Comm comm)
{
    diag = RolloutDiag{};
    const int n_loc = in.n_loc;
    const int S = std::max(1, cfg.n_substeps);
    const int64_t dti_sub = (cfg.dti_l1 > 0 && S > 0 && (cfg.dti_l1 % (int64_t)S) == 0)
                          ? (cfg.dti_l1 / (int64_t)S) : 0;

    int pre_ok_loc = (cfg.pot_lease != nullptr && cfg.frame.valid && dti_sub > 0 &&
                      cfg.hooks.get_gravkick_factor != nullptr &&
                      cfg.hooks.get_drift_factor != nullptr &&
                      cfg.hooks.get_phys_dt != nullptr) ? 1 : 0;
    if(pre_ok_loc && !g_ws.ensure((size_t)std::max(0, n_loc))) {pre_ok_loc = 0;}

    std::vector<double> px, py, pz, vx, vy, vz, ax, ay, az;
    std::vector<double> ax_cur, ay_cur, az_cur;
    std::vector<double> jx_cur, jy_cur, jz_cur, jx_new, jy_new, jz_new;
    std::vector<double> x0_sub, y0_sub, z0_sub, vx0_sub, vy0_sub, vz0_sub;
    std::vector<double> vpre_x, vpre_y, vpre_z;
    std::vector<int64_t> dti_sub_arr;
    std::vector<double> dtk_ex;
    std::vector<double> com_ax, com_ay, com_az, cdx1, cdy1, cdz1, cdvx1, cdvy1, cdvz1;
    std::vector<int> hermite_idx, eval_idx, eval_herm_idx;
    std::map<int64_t, std::vector<int>> sub_buckets;
    std::map<int64_t, std::vector<int>> herm_buckets;
    std::vector<double> sub_px, sub_py, sub_pz, sub_ax, sub_ay, sub_az;
    JerkScratch jerk_sc;
    int n_bin_expected = 0;
    int unrep_loc = 0;
    bool any_hermite_loc = false;
    if(pre_ok_loc && n_loc > 0) {
        try {
            px.assign(in.x0,  in.x0  + n_loc);
            py.assign(in.y0,  in.y0  + n_loc);
            pz.assign(in.z0,  in.z0  + n_loc);
            vx.assign(in.vx0, in.vx0 + n_loc);
            vy.assign(in.vy0, in.vy0 + n_loc);
            vz.assign(in.vz0, in.vz0 + n_loc);
            ax.assign(n_loc, 0.0); ay.assign(n_loc, 0.0); az.assign(n_loc, 0.0);
            ax_cur.assign(n_loc, 0.0); ay_cur.assign(n_loc, 0.0); az_cur.assign(n_loc, 0.0);
            vpre_x.assign(n_loc, 0.0); vpre_y.assign(n_loc, 0.0); vpre_z.assign(n_loc, 0.0);
            dti_sub_arr.assign(n_loc, 0LL);
            dtk_ex.assign(n_loc, 0.0);
            for(int i = 0; i < n_loc; ++i) {
                if(is_binary_superstep_particle(cfg, in, i)) {
                    n_bin_expected++;
                } else {
                    int64_t n_sub_i = (int64_t)S;
                    if(in.dti_i != nullptr && in.dti_i[i] > 0 && in.dti_i[i] < cfg.dti_l1) {
                        if((cfg.dti_l1 % in.dti_i[i]) == 0) {
                            n_sub_i = std::max<int64_t>((int64_t)S, cfg.dti_l1 / in.dti_i[i]);
                        } else {
                            const int64_t r = (cfg.dti_l1 + in.dti_i[i] - 1) / in.dti_i[i];
                            int64_t p = std::max<int64_t>((int64_t)S, 1LL);
                            while(p < r && p <= (cfg.dti_l1 / 4) && (cfg.dti_l1 % (p * 2)) == 0) {p *= 2;}
                            if(p < r) {
                                unrep_loc = 1;
                                pre_ok_loc = 0;
                                break;
                            }
                            n_sub_i = p;
                        }
                    }
                    const int64_t dti_sub_i = (n_sub_i > 0 && (cfg.dti_l1 % n_sub_i) == 0)
                                            ? (cfg.dti_l1 / n_sub_i) : 0;
                    if(dti_sub_i < 2 || (dti_sub_i & 1) != 0) {
                        unrep_loc = 1;
                        pre_ok_loc = 0;
                        break;
                    }
                    sub_buckets[n_sub_i].push_back(i);
                    if(is_hermite_particle(cfg, in, i)) {
                        hermite_idx.push_back(i);
                        herm_buckets[n_sub_i].push_back(i);
                    } else {
                        dti_sub_arr[i] = dti_sub_i;
                    }
                }
            }
            any_hermite_loc = !hermite_idx.empty();
            if(any_hermite_loc) {
                jx_cur.assign(n_loc, 0.0); jy_cur.assign(n_loc, 0.0); jz_cur.assign(n_loc, 0.0);
                jx_new.assign(n_loc, 0.0); jy_new.assign(n_loc, 0.0); jz_new.assign(n_loc, 0.0);
                x0_sub.resize(n_loc); y0_sub.resize(n_loc); z0_sub.resize(n_loc);
                vx0_sub.resize(n_loc); vy0_sub.resize(n_loc); vz0_sub.resize(n_loc);
                jerk_sc.reserve(hermite_idx.size());
            }
            if(sub_buckets.size() > 1 || (n_bin_expected > 0 && !sub_buckets.empty())) {
                sub_px.resize((size_t)n_loc); sub_py.resize((size_t)n_loc); sub_pz.resize((size_t)n_loc);
                sub_ax.resize((size_t)n_loc); sub_ay.resize((size_t)n_loc); sub_az.resize((size_t)n_loc);
            }
            if(sub_buckets.size() > 1 || n_bin_expected > 0) {eval_idx.reserve((size_t)n_loc);}
            if(any_hermite_loc) {eval_herm_idx.reserve(hermite_idx.size());}
            if(cfg.single_star_binary) {
                com_ax.assign(n_loc, 0.0); com_ay.assign(n_loc, 0.0); com_az.assign(n_loc, 0.0);
                cdx1.assign(n_loc, 0.0);   cdy1.assign(n_loc, 0.0);   cdz1.assign(n_loc, 0.0);
                cdvx1.assign(n_loc, 0.0);  cdvy1.assign(n_loc, 0.0);  cdvz1.assign(n_loc, 0.0);
            }
        } catch(...) {
            pre_ok_loc = 0;
        }
    }
    int pre_loc_arr[2] = {pre_ok_loc ? 0 : 1, unrep_loc};
    int pre_glob_arr[2] = {0, 0};
    MPI_Allreduce(pre_loc_arr, pre_glob_arr, 2, MPI_INT, MPI_MAX, comm);
    if(pre_glob_arr[1] != 0) {diag.substep_unrepresentable = true;}
    if(pre_glob_arr[0] != 0) {return false;}

    /* Compute exact planned synchronous GPU launches across ranks (including +2 initial Hermite
     * jerk force evaluations and exact union of Hermite endpoint ticks). */
    int64_t n_sub_max_loc = 0, sum_n_sub_loc = 0, herm_max_loc = 0, herm_sum_loc = 0;
    for(const auto &kv : sub_buckets) {
        if(kv.first > n_sub_max_loc) {n_sub_max_loc = kv.first;}
        sum_n_sub_loc += kv.first;
    }
    for(const auto &kv : herm_buckets) {
        if(!kv.second.empty()) {
            if(kv.first > herm_max_loc) {herm_max_loc = kv.first;}
            herm_sum_loc += kv.first;
        }
    }
    bool can_sweep_loc = (n_sub_max_loc > 0);
    for(const auto &kv : sub_buckets) {
        if(kv.first <= 0 || (n_sub_max_loc % kv.first) != 0) {can_sweep_loc = false; break;}
    }
    int64_t herm_ticks_loc = 0;
    if(any_hermite_loc) {
        if(can_sweep_loc) {
            bool herm_nested = (herm_max_loc > 0);
            for(const auto &kv : herm_buckets) {
                if(!kv.second.empty() && (herm_max_loc % kv.first) != 0) {
                    herm_nested = false;
                    break;
                }
            }
            if(herm_nested) {
                herm_ticks_loc = herm_max_loc;
            } else if(n_sub_max_loc <= 65536LL) {
                for(int64_t s1 = 1; s1 <= n_sub_max_loc; ++s1) {
                    for(const auto &kv : herm_buckets) {
                        if(kv.second.empty()) {continue;}
                        const int64_t stride_b = n_sub_max_loc / kv.first;
                        if((s1 % stride_b) == 0) {herm_ticks_loc++; break;}
                    }
                }
            } else {
                herm_ticks_loc = std::min(n_sub_max_loc, herm_sum_loc);
            }
        } else {
            herm_ticks_loc = herm_sum_loc;
        }
    }
    const int64_t herm_launches_loc = any_hermite_loc ? (2LL + 2LL * herm_ticks_loc) : 0LL;
    const int64_t planned_loc = (can_sweep_loc ? n_sub_max_loc : sum_n_sub_loc)
                              + herm_launches_loc
                              + (n_bin_expected > 0 ? 1LL : 0LL)
                              + (n_loc > 0 ? 1LL : 0LL);

    /* Zero-GPU fast budget pre-check when every populated rank already has a calibrated
     * per-(gen, batch-bucket) latency EMA; every 4th precheck deferral (matched to the caller's
     * 4-substep cooldown -> ~16 substeps total) runs a fresh t0 re-probe that resets the bucket
     * EMA directly so recovery from a transient contention spike takes 1 probe. */
    const int bkt_t0 = batch_size_bucket(n_loc);
    bool is_reprobe = false;
    if(cfg.max_rollout_ms > 0.0) {
        const bool have_ema = (n_loc <= 0) ||
                              (g_eval_lat_bkt[bkt_t0].valid &&
                               g_eval_lat_bkt[bkt_t0].gen == cfg.frame.generation);
        const double pre_est_loc = (n_loc > 0 && have_ema)
            ? ((double)planned_loc * g_eval_lat_bkt[bkt_t0].ms) : 0.0;
        double pre_bud_loc[3] = {(double)planned_loc, pre_est_loc, have_ema ? 0.0 : 1.0};
        double pre_bud_glob[3] = {0.0, 0.0, 0.0};
        MPI_Allreduce(pre_bud_loc, pre_bud_glob, 3, MPI_DOUBLE, MPI_MAX, comm);
        if(pre_bud_glob[2] == 0.0 && pre_bud_glob[1] > cfg.max_rollout_ms) {
            g_pre_defer_cnt++;
            if((g_pre_defer_cnt % 4ULL) != 0ULL) {
                diag.launches_planned = (int64_t)pre_bud_glob[0];
                diag.budget_deferred  = true;
                diag.budget_precheck  = true;
                return false;
            }
            is_reprobe = true;
        }
    }

    /* Evaluate Neural Potential ONCE at t0 (in live Galilean frame x0(t0)) BEFORE paying for
     * multi-substep work; this single call simultaneously verifies da_t0_rms and live-calibrates
     * per-launch GPU latency for this exact model generation and batch-size bucket. */
    double x0_t0[3];
    eval_frame_origin_at_ti(cfg, cfg.ti_start, x0_t0);
    int ok_t0_loc = 1;
    double da_sq_loc = 0.0, a_sq_loc = 0.0;
    double t0_ev_ms = 0.0;
    if(n_loc > 0) {
        if(!eval_neural_accel_batch(cfg, x0_t0, px.data(), py.data(), pz.data(), n_loc,
                                    ax.data(), ay.data(), az.data(),
                                    diag.ood_rejects, diag.nonfinite_rejects, &t0_ev_ms)) {
            ok_t0_loc = 0;
        } else if(in.ax0 && in.ay0 && in.az0) {
            for(int i = 0; i < n_loc; ++i) {
                const double ex = ax[i] - in.ax0[i];
                const double ey = ay[i] - in.ay0[i];
                const double ez = az[i] - in.az0[i];
                da_sq_loc += ex * ex + ey * ey + ez * ez;
                a_sq_loc  += in.ax0[i] * in.ax0[i] + in.ay0[i] * in.ay0[i] + in.az0[i] * in.az0[i];
                /* Seed the opening half-kick from exact native short-range GravAccel at t0. */
                ax_cur[i] = in.ax0[i];
                ay_cur[i] = in.ay0[i];
                az_cur[i] = in.az0[i];
            }
        } else {
            ax_cur = ax; ay_cur = ay; az_cur = az;
        }
        if(is_reprobe && ok_t0_loc && t0_ev_ms > 0.0) {
            g_eval_lat_bkt[bkt_t0].gen   = cfg.frame.generation;
            g_eval_lat_bkt[bkt_t0].ms    = t0_ev_ms;
            g_eval_lat_bkt[bkt_t0].valid = true;
        }
    }
    const int64_t planned_rem_loc = std::max<int64_t>(0LL, planned_loc - (n_loc > 0 ? 1LL : 0LL));
    const double ema_ms = (n_loc > 0 && g_eval_lat_bkt[bkt_t0].valid &&
                           g_eval_lat_bkt[bkt_t0].gen == cfg.frame.generation)
                        ? g_eval_lat_bkt[bkt_t0].ms : t0_ev_ms;
    const double rank_launch_ms = ema_ms;
    const double est_rollout_ms_loc = (n_loc > 0)
        ? (t0_ev_ms + (double)planned_rem_loc * rank_launch_ms) : 0.0;

    int ok_t0_all = 0;
    MPI_Allreduce(&ok_t0_loc, &ok_t0_all, 1, MPI_INT, MPI_LAND, comm);
    double da_loc_arr[2] = {da_sq_loc, a_sq_loc};
    double da_glob[2]    = {0.0, 0.0};
    MPI_Allreduce(da_loc_arr, da_glob, 2, MPI_DOUBLE, MPI_SUM, comm);
    double budget_loc[2] = {(double)planned_loc, est_rollout_ms_loc};
    double budget_glob[2] = {0.0, 0.0};
    MPI_Allreduce(budget_loc, budget_glob, 2, MPI_DOUBLE, MPI_MAX, comm);
    diag.launches_planned = (int64_t)budget_glob[0];
    diag.da_t0_rms = (da_glob[1] > 0.0) ? std::sqrt(da_glob[0] / da_glob[1]) : 0.0;
    if(!ok_t0_all) {return false;}
    diag.da_t0_measured = true;
    if(cfg.max_da_t0_rms > 0.0 && diag.da_t0_rms > cfg.max_da_t0_rms) {
        diag.da_t0_rejected = true;
        return false;
    }
    if(cfg.max_rollout_ms > 0.0 && budget_glob[1] > cfg.max_rollout_ms) {
        diag.budget_deferred = true;
        return false;
    }
    g_pre_defer_cnt = 0ULL;

    /* Apply PM opening kick ONCE before the first drift when PM is synchronized at t0,
     * preserving native closing-kick ownership at t1. */
    if(cfg.pm_synced_at_t0 && cfg.dtk_pm_open != 0.0 && in.ax_pm0 && in.ay_pm0 && in.az_pm0) {
        for(int i = 0; i < n_loc; ++i) {
            vx[i] += cfg.dtk_pm_open * in.ax_pm0[i];
            vy[i] += cfg.dtk_pm_open * in.ay_pm0[i];
            vz[i] += cfg.dtk_pm_open * in.az_pm0[i];
        }
    }

    int ok_loc = 1;
    if(any_hermite_loc) {
        if(!eval_neural_jerk_subset(cfg, x0_t0, hermite_idx, px.data(), py.data(), pz.data(),
                                    vx.data(), vy.data(), vz.data(), jerk_sc,
                                    jx_cur.data(), jy_cur.data(), jz_cur.data(),
                                    diag.ood_rejects, diag.nonfinite_rejects)) {
            ok_loc = 0;
        }
    }

    /* Budget-bounded block-timestep symplectic KDK (and 4th-order Hermite) in the co-moving
     * Galilean frame x0(t) = x0(t0) + v0 * drift_factor(t0, t) on pure on-the-fly Neural Potential
     * a_theta(x, t) = -grad Phi_theta(x - x0(t)). Buckets ending at the same finest-level tick
     * share one batched GPU force launch (max_b n_sub_b launches, O(sum_i dti_l1/dti_i) evals). */
    auto run_open_bucket = [&](const std::vector<int> &b_idx, bool b_has_herm,
                               int64_t ti_a, int64_t ti_mid, int64_t ti_b) {
        for(int i : b_idx) {
            if(b_has_herm && is_hermite_particle(cfg, in, i)) {
                x0_sub[i] = px[i]; y0_sub[i] = py[i]; z0_sub[i] = pz[i];
                vx0_sub[i] = vx[i]; vy0_sub[i] = vy[i]; vz0_sub[i] = vz[i];
                const double dt  = cfg.hooks.get_phys_dt(cfg.hooks.user_ctx, i, ti_a, ti_b);
                const double dt2 = 0.5 * dt * dt;
                const double dt3 = dt * dt * dt / 6.0;
                double a_eff[3]  = {ax_cur[i], ay_cur[i], az_cur[i]};
                if(cfg.box_shearing && cfg.hooks.eval_shearing_coriolis_boris != nullptr) {
                    const double u[3] = {vx[i], vy[i], vz[i]};
                    double a_cor[3] = {0.0, 0.0, 0.0};
                    bool det_ok = true;
                    cfg.hooks.eval_shearing_coriolis_boris(u, a_eff, dt, cfg.shearing_phi_coord,
                                                           cfg.shearing_omega, a_cor, &det_ok);
                    if(!det_ok) {diag.boris_det_rejects++; ok_loc = 0; break;}
                    a_eff[0] += a_cor[0]; a_eff[1] += a_cor[1]; a_eff[2] += a_cor[2];
                }
                double dv_ng[3] = {0.0, 0.0, 0.0};
                if(in.has_gas && in.has_gas[i] && cfg.hooks.eval_nongrav_gas_kick != nullptr) {
                    cfg.hooks.eval_nongrav_gas_kick(cfg.hooks.user_ctx, i, ti_a, ti_b, dv_ng);
                }
                const double a_ng[3] = {
                    (dt > 0.0) ? (dv_ng[0] / dt) : 0.0,
                    (dt > 0.0) ? (dv_ng[1] / dt) : 0.0,
                    (dt > 0.0) ? (dv_ng[2] / dt) : 0.0
                };
                double pos[3] = {
                    px[i] + dt * vx[i] + dt2 * (a_eff[0] + a_ng[0]) + dt3 * jx_cur[i],
                    py[i] + dt * vy[i] + dt2 * (a_eff[1] + a_ng[1]) + dt3 * jy_cur[i],
                    pz[i] + dt * vz[i] + dt2 * (a_eff[2] + a_ng[2]) + dt3 * jz_cur[i]
                };
                double vel_p[3] = {
                    vx[i] + dt * a_eff[0] + dv_ng[0] + dt2 * jx_cur[i],
                    vy[i] + dt * a_eff[1] + dv_ng[1] + dt2 * jy_cur[i],
                    vz[i] + dt * a_eff[2] + dv_ng[2] + dt2 * jz_cur[i]
                };
                wrap_particle_pos_and_vel(pos, vel_p, cfg.periodic, cfg.BoxSize);
                px[i] = pos[0]; py[i] = pos[1]; pz[i] = pos[2];
                vx[i] = vel_p[0]; vy[i] = vel_p[1]; vz[i] = vel_p[2];
                continue;
            }
            const double dtk1 = cfg.hooks.get_gravkick_factor(cfg.hooks.user_ctx, i, ti_a, ti_mid);
            const double dtd  = cfg.hooks.get_drift_factor(cfg.hooks.user_ctx, i, ti_a, ti_b);
            double a_eff[3]   = {ax_cur[i], ay_cur[i], az_cur[i]};
            if(cfg.box_shearing && cfg.hooks.eval_shearing_coriolis_boris != nullptr) {
                const double dt_hk = cfg.hooks.get_phys_dt(cfg.hooks.user_ctx, i, ti_a, ti_mid);
                const double u[3]  = {vx[i], vy[i], vz[i]};
                double a_cor[3]    = {0.0, 0.0, 0.0};
                bool det_ok = true;
                cfg.hooks.eval_shearing_coriolis_boris(u, a_eff, dt_hk, cfg.shearing_phi_coord,
                                                       cfg.shearing_omega, a_cor, &det_ok);
                if(!det_ok) {diag.boris_det_rejects++; ok_loc = 0; break;}
                a_eff[0] += a_cor[0]; a_eff[1] += a_cor[1]; a_eff[2] += a_cor[2];
            }
            double dv_ng[3] = {0.0, 0.0, 0.0};
            if(in.has_gas && in.has_gas[i] && cfg.hooks.eval_nongrav_gas_kick != nullptr) {
                cfg.hooks.eval_nongrav_gas_kick(cfg.hooks.user_ctx, i, ti_a, ti_mid, dv_ng);
            }
            double vel_k[3] = {
                vx[i] + dtk1 * a_eff[0] + dv_ng[0],
                vy[i] + dtk1 * a_eff[1] + dv_ng[1],
                vz[i] + dtk1 * a_eff[2] + dv_ng[2]
            };
            double pos[3] = {px[i] + dtd * vel_k[0], py[i] + dtd * vel_k[1], pz[i] + dtd * vel_k[2]};
            wrap_particle_pos_and_vel(pos, vel_k, cfg.periodic, cfg.BoxSize);
            px[i] = pos[0]; py[i] = pos[1]; pz[i] = pos[2];
            vx[i] = vel_k[0]; vy[i] = vel_k[1]; vz[i] = vel_k[2];
        }
    };

    auto run_close_bucket = [&](const std::vector<int> &b_idx, bool b_has_herm,
                                int64_t ti_a, int64_t ti_mid, int64_t ti_b) {
        for(int i : b_idx) {
            if(b_has_herm && is_hermite_particle(cfg, in, i)) {
                const double dt  = cfg.hooks.get_phys_dt(cfg.hooks.user_ctx, i, ti_a, ti_b);
                const double dt2 = dt * dt;
                double a0_eff[3] = {ax_cur[i], ay_cur[i], az_cur[i]};
                double a1_eff[3] = {ax[i], ay[i], az[i]};
                if(cfg.box_shearing && cfg.hooks.eval_shearing_coriolis_boris != nullptr) {
                    const double u0[3] = {vx0_sub[i], vy0_sub[i], vz0_sub[i]};
                    const double u1[3] = {vx[i], vy[i], vz[i]};
                    double c0[3] = {0.0, 0.0, 0.0}, c1[3] = {0.0, 0.0, 0.0};
                    bool ok0 = true, ok1 = true;
                    cfg.hooks.eval_shearing_coriolis_boris(u0, a0_eff, dt, cfg.shearing_phi_coord, cfg.shearing_omega, c0, &ok0);
                    cfg.hooks.eval_shearing_coriolis_boris(u1, a1_eff, dt, cfg.shearing_phi_coord, cfg.shearing_omega, c1, &ok1);
                    if(!ok0 || !ok1) {diag.boris_det_rejects++; ok_loc = 0; break;}
                    for(int d = 0; d < 3; ++d) {a0_eff[d] += c0[d]; a1_eff[d] += c1[d];}
                }
                double dv_ng[3] = {0.0, 0.0, 0.0};
                if(in.has_gas && in.has_gas[i] && cfg.hooks.eval_nongrav_gas_kick != nullptr) {
                    cfg.hooks.eval_nongrav_gas_kick(cfg.hooks.user_ctx, i, ti_a, ti_b, dv_ng);
                }
                double v1[3] = {
                    vx0_sub[i] + 0.5 * dt * (a0_eff[0] + a1_eff[0]) + dv_ng[0] + (dt2 / 12.0) * (jx_cur[i] - jx_new[i]),
                    vy0_sub[i] + 0.5 * dt * (a0_eff[1] + a1_eff[1]) + dv_ng[1] + (dt2 / 12.0) * (jy_cur[i] - jy_new[i]),
                    vz0_sub[i] + 0.5 * dt * (a0_eff[2] + a1_eff[2]) + dv_ng[2] + (dt2 / 12.0) * (jz_cur[i] - jz_new[i])
                };
                double pos[3] = {
                    x0_sub[i] + 0.5 * dt * (vx0_sub[i] + v1[0]) + (dt2 / 12.0) * (a0_eff[0] - a1_eff[0]),
                    y0_sub[i] + 0.5 * dt * (vy0_sub[i] + v1[1]) + (dt2 / 12.0) * (a0_eff[1] - a1_eff[1]),
                    z0_sub[i] + 0.5 * dt * (vz0_sub[i] + v1[2]) + (dt2 / 12.0) * (a0_eff[2] - a1_eff[2])
                };
                wrap_particle_pos_and_vel(pos, v1, cfg.periodic, cfg.BoxSize);
                px[i] = pos[0]; py[i] = pos[1]; pz[i] = pos[2];
                vx[i] = v1[0]; vy[i] = v1[1]; vz[i] = v1[2];
                ax_cur[i] = ax[i]; ay_cur[i] = ay[i]; az_cur[i] = az[i];
                jx_cur[i] = jx_new[i]; jy_cur[i] = jy_new[i]; jz_cur[i] = jz_new[i];
                continue;
            }
            const double dtk2 = cfg.hooks.get_gravkick_factor(cfg.hooks.user_ctx, i, ti_mid, ti_b);
            double a_eff[3]   = {ax[i], ay[i], az[i]};
            if(cfg.box_shearing && cfg.hooks.eval_shearing_coriolis_boris != nullptr) {
                const double dt_hk = cfg.hooks.get_phys_dt(cfg.hooks.user_ctx, i, ti_mid, ti_b);
                const double u[3]  = {vx[i], vy[i], vz[i]};
                double a_cor[3]    = {0.0, 0.0, 0.0};
                bool det_ok = true;
                cfg.hooks.eval_shearing_coriolis_boris(u, a_eff, dt_hk, cfg.shearing_phi_coord,
                                                       cfg.shearing_omega, a_cor, &det_ok);
                if(!det_ok) {diag.boris_det_rejects++; ok_loc = 0; break;}
                a_eff[0] += a_cor[0]; a_eff[1] += a_cor[1]; a_eff[2] += a_cor[2];
            }
            double dv_ng[3] = {0.0, 0.0, 0.0};
            if(in.has_gas && in.has_gas[i] && cfg.hooks.eval_nongrav_gas_kick != nullptr) {
                cfg.hooks.eval_nongrav_gas_kick(cfg.hooks.user_ctx, i, ti_mid, ti_b, dv_ng);
            }
            vx[i] += dtk2 * a_eff[0] + dv_ng[0];
            vy[i] += dtk2 * a_eff[1] + dv_ng[1];
            vz[i] += dtk2 * a_eff[2] + dv_ng[2];
            ax_cur[i] = ax[i]; ay_cur[i] = ay[i]; az_cur[i] = az[i];
        }
    };

    if(ok_loc && can_sweep_loc && n_sub_max_loc > 0) {
        const int64_t dti_finest = cfg.dti_l1 / n_sub_max_loc;

        for(int64_t step = 0; step < n_sub_max_loc && ok_loc; ++step) {
            /* 1. Opening half-kick + drift for every bucket starting at finest tick `step`. */
            for(const auto &kv : sub_buckets) {
                const int64_t n_sub_b  = kv.first;
                const int64_t stride_b = n_sub_max_loc / n_sub_b;
                if((step % stride_b) != 0) {continue;}
                const int64_t dti_sub_b = cfg.dti_l1 / n_sub_b;
                const int64_t ti_a      = cfg.ti_start + step * dti_finest;
                const int64_t ti_mid    = ti_a + dti_sub_b / 2;
                const int64_t ti_b      = ti_a + dti_sub_b;
                const auto h_it = herm_buckets.find(n_sub_b);
                const bool b_has_herm = (h_it != herm_buckets.end() && !h_it->second.empty());
                run_open_bucket(kv.second, b_has_herm, ti_a, ti_mid, ti_b);
                if(!ok_loc) {break;}
            }
            if(!ok_loc) {break;}

            /* 2. Single batched GPU force evaluation at co-moving x0(ti_end_tick) across all
             *    buckets ending at tick `step + 1`. */
            const int64_t step1 = step + 1;
            const int64_t ti_end_tick = cfg.ti_start + step1 * dti_finest;
            double x0_tick[3];
            eval_frame_origin_at_ti(cfg, ti_end_tick, x0_tick);

            const bool single_all = (sub_buckets.size() == 1 && n_bin_expected == 0);
            if(single_all) {
                if(!eval_neural_accel_batch(cfg, x0_tick, px.data(), py.data(), pz.data(), n_loc,
                                            ax.data(), ay.data(), az.data(),
                                            diag.ood_rejects, diag.nonfinite_rejects)) {
                    ok_loc = 0;
                    break;
                }
                if(any_hermite_loc) {
                    if(!eval_neural_jerk_subset(cfg, x0_tick, hermite_idx, px.data(), py.data(), pz.data(),
                                                vx.data(), vy.data(), vz.data(), jerk_sc,
                                                jx_new.data(), jy_new.data(), jz_new.data(),
                                                diag.ood_rejects, diag.nonfinite_rejects)) {
                        ok_loc = 0;
                        break;
                    }
                }
            } else {
                eval_idx.clear();
                eval_herm_idx.clear();
                for(const auto &kv : sub_buckets) {
                    const int64_t stride_b = n_sub_max_loc / kv.first;
                    if((step1 % stride_b) != 0) {continue;}
                    eval_idx.insert(eval_idx.end(), kv.second.begin(), kv.second.end());
                    const auto h_it = herm_buckets.find(kv.first);
                    if(h_it != herm_buckets.end() && !h_it->second.empty()) {
                        eval_herm_idx.insert(eval_herm_idx.end(), h_it->second.begin(), h_it->second.end());
                    }
                }
                const int ns = (int)eval_idx.size();
                if(ns > 0) {
                    for(int k = 0; k < ns; ++k) {
                        const int i = eval_idx[(size_t)k];
                        sub_px[(size_t)k] = px[i]; sub_py[(size_t)k] = py[i]; sub_pz[(size_t)k] = pz[i];
                    }
                    if(!eval_neural_accel_batch(cfg, x0_tick, sub_px.data(), sub_py.data(), sub_pz.data(), ns,
                                                sub_ax.data(), sub_ay.data(), sub_az.data(),
                                                diag.ood_rejects, diag.nonfinite_rejects)) {
                        ok_loc = 0;
                        break;
                    }
                    for(int k = 0; k < ns; ++k) {
                        const int i = eval_idx[(size_t)k];
                        ax[i] = sub_ax[(size_t)k]; ay[i] = sub_ay[(size_t)k]; az[i] = sub_az[(size_t)k];
                    }
                }
                if(!eval_herm_idx.empty()) {
                    if(!eval_neural_jerk_subset(cfg, x0_tick, eval_herm_idx, px.data(), py.data(), pz.data(),
                                                vx.data(), vy.data(), vz.data(), jerk_sc,
                                                jx_new.data(), jy_new.data(), jz_new.data(),
                                                diag.ood_rejects, diag.nonfinite_rejects)) {
                        ok_loc = 0;
                        break;
                    }
                }
            }

            /* 3. Closing half-kick (or Hermite corrector) for every bucket ending at `step + 1`. */
            for(const auto &kv : sub_buckets) {
                const int64_t n_sub_b  = kv.first;
                const int64_t stride_b = n_sub_max_loc / n_sub_b;
                if((step1 % stride_b) != 0) {continue;}
                const int64_t dti_sub_b = cfg.dti_l1 / n_sub_b;
                const int64_t ti_b      = ti_end_tick;
                const int64_t ti_a      = ti_b - dti_sub_b;
                const int64_t ti_mid    = ti_a + dti_sub_b / 2;
                const auto h_it = herm_buckets.find(n_sub_b);
                const bool b_has_herm = (h_it != herm_buckets.end() && !h_it->second.empty());
                run_close_bucket(kv.second, b_has_herm, ti_a, ti_mid, ti_b);
                if(!ok_loc) {break;}
            }
        }
    } else if(ok_loc) {
        /* Fallback independent bucket sweep when non-power-of-2 bucket sizes do not divide n_sub_max. */
        for(const auto &kv : sub_buckets) {
            if(!ok_loc) {break;}
            const int64_t n_sub_b = kv.first;
            const std::vector<int> &b_idx = kv.second;
            const int64_t dti_sub_b = cfg.dti_l1 / n_sub_b;
            const auto h_it = herm_buckets.find(n_sub_b);
            const bool b_has_herm = (h_it != herm_buckets.end() && !h_it->second.empty());
            const bool b_is_all   = ((int)b_idx.size() == n_loc && n_bin_expected == 0);
            for(int64_t sub = 0; sub < n_sub_b && ok_loc; ++sub) {
                const int64_t ti_a   = cfg.ti_start + sub * dti_sub_b;
                const int64_t ti_mid = ti_a + dti_sub_b / 2;
                const int64_t ti_b   = ti_a + dti_sub_b;
                run_open_bucket(b_idx, b_has_herm, ti_a, ti_mid, ti_b);
                if(!ok_loc) {break;}
                double x0_b[3];
                eval_frame_origin_at_ti(cfg, ti_b, x0_b);
                if(b_is_all) {
                    if(!eval_neural_accel_batch(cfg, x0_b, px.data(), py.data(), pz.data(), n_loc,
                                                ax.data(), ay.data(), az.data(),
                                                diag.ood_rejects, diag.nonfinite_rejects)) {
                        ok_loc = 0;
                        break;
                    }
                } else {
                    const int ns = (int)b_idx.size();
                    for(int k = 0; k < ns; ++k) {
                        const int i = b_idx[(size_t)k];
                        sub_px[(size_t)k] = px[i]; sub_py[(size_t)k] = py[i]; sub_pz[(size_t)k] = pz[i];
                    }
                    if(!eval_neural_accel_batch(cfg, x0_b, sub_px.data(), sub_py.data(), sub_pz.data(), ns,
                                                sub_ax.data(), sub_ay.data(), sub_az.data(),
                                                diag.ood_rejects, diag.nonfinite_rejects)) {
                        ok_loc = 0;
                        break;
                    }
                    for(int k = 0; k < ns; ++k) {
                        const int i = b_idx[(size_t)k];
                        ax[i] = sub_ax[(size_t)k]; ay[i] = sub_ay[(size_t)k]; az[i] = sub_az[(size_t)k];
                    }
                }
                if(b_has_herm) {
                    if(!eval_neural_jerk_subset(cfg, x0_b, h_it->second, px.data(), py.data(), pz.data(),
                                                vx.data(), vy.data(), vz.data(), jerk_sc,
                                                jx_new.data(), jy_new.data(), jz_new.data(),
                                                diag.ood_rejects, diag.nonfinite_rejects)) {
                        ok_loc = 0;
                        break;
                    }
                }
                run_close_bucket(b_idx, b_has_herm, ti_a, ti_mid, ti_b);
            }
        }
    }

    /* Canonical single-star binary super-stepping (flag >= 2): COM opening kick with COM_GravAccel,
     * COM drift with canonical super_timestepped_sink_com_velocity (+ PM opening impulse), internal
     * binary orbit update via canonical core/ helper, and COM closing kick using pure-ML Neural Potential. */
    if(ok_loc && n_bin_expected > 0) {
        if(!cfg.single_star_binary || !cfg.hooks.eval_binary_superstep ||
           !in.ax_com0 || !in.ay_com0 || !in.az_com0 ||
           !in.com_vx0 || !in.com_vy0 || !in.com_vz0 ||
           !in.comp_dx0 || !in.comp_dy0 || !in.comp_dz0 ||
           !in.comp_dvx0 || !in.comp_dvy0 || !in.comp_dvz0 ||
           !in.comp_mass_frac) {
            ok_loc = 0;
        } else {
            std::vector<int> bin_idx;
            std::vector<double> b_cx, b_cy, b_cz, b_acx, b_acy, b_acz;
            int n_bin_done = 0;
            try {
                for(int i = 0; i < n_loc; ++i) {
                    if(!is_binary_superstep_particle(cfg, in, i)) {continue;}
                    const double dt_tot = cfg.hooks.get_phys_dt(cfg.hooks.user_ctx, i, cfg.ti_start, cfg.ti_end);
                    const double dtd    = cfg.hooks.get_drift_factor(cfg.hooks.user_ctx, i, cfg.ti_start, cfg.ti_end);
                    const double dtk1   = cfg.hooks.get_gravkick_factor(cfg.hooks.user_ctx, i, cfg.ti_start, cfg.ti_start + cfg.dti_l1 / 2);
                    const double acom0[3] = {in.ax_com0[i], in.ay_com0[i], in.az_com0[i]};
                    const double fm = in.comp_mass_frac[i];
                    /* Canonical COM velocity from super_timestepped_sink_com_velocity plus any PM opening impulse. */
                    double v_com[3] = {in.com_vx0[i] + (vx[i] - in.vx0[i]) + dtk1 * acom0[0],
                                       in.com_vy0[i] + (vy[i] - in.vy0[i]) + dtk1 * acom0[1],
                                       in.com_vz0[i] + (vz[i] - in.vz0[i]) + dtk1 * acom0[2]};
                    double p3[3]    = {px[i] + dtd * v_com[0], py[i] + dtd * v_com[1], pz[i] + dtd * v_com[2]};
                    double v3[3]    = {vx[i] + dtk1 * acom0[0], vy[i] + dtk1 * acom0[1], vz[i] + dtk1 * acom0[2]};
                    double cdx[3]   = {in.comp_dx0[i],  in.comp_dy0[i],  in.comp_dz0[i]};
                    double cdv[3]   = {in.comp_dvx0[i], in.comp_dvy0[i], in.comp_dvz0[i]};
                    double acom_dummy[3] = {acom0[0], acom0[1], acom0[2]};
                    if(!cfg.hooks.eval_binary_superstep(cfg.hooks.user_ctx, i, dt_tot, p3, v3, cdx, cdv, acom_dummy)) {
                        ok_loc = 0;
                        break;
                    }
                    wrap_particle_pos_and_vel(p3, v3, cfg.periodic, cfg.BoxSize);
                    px[i] = p3[0]; py[i] = p3[1]; pz[i] = p3[2];
                    vx[i] = v3[0]; vy[i] = v3[1]; vz[i] = v3[2];
                    cdx1[i] = cdx[0]; cdy1[i] = cdx[1]; cdz1[i] = cdx[2];
                    cdvx1[i] = cdv[0]; cdvy1[i] = cdv[1]; cdvz1[i] = cdv[2];
                    /* Evolved COM position = p3 + (comp_Mass / (Mass + comp_Mass)) * comp_dx1 */
                    double pc[3] = {p3[0] + fm * cdx[0], p3[1] + fm * cdx[1], p3[2] + fm * cdx[2]};
                    wrap_periodic_pos(pc, cfg.periodic, cfg.BoxSize);
                    bin_idx.push_back(i);
                    b_cx.push_back(pc[0]); b_cy.push_back(pc[1]); b_cz.push_back(pc[2]);
                    n_bin_done++;
                }
                if(ok_loc && n_bin_done != n_bin_expected) {ok_loc = 0;}
                if(ok_loc && !bin_idx.empty()) {
                    const int nb = (int)bin_idx.size();
                    b_acx.assign(nb, 0.0); b_acy.assign(nb, 0.0); b_acz.assign(nb, 0.0);
                    double x0_end[3];
                    eval_frame_origin_at_ti(cfg, cfg.ti_end, x0_end);
                    if(!eval_neural_accel_batch(cfg, x0_end, b_cx.data(), b_cy.data(), b_cz.data(), nb,
                                                b_acx.data(), b_acy.data(), b_acz.data(),
                                                diag.ood_rejects, diag.nonfinite_rejects)) {
                        ok_loc = 0;
                    } else {
                        for(int k = 0; k < nb; ++k) {
                            const int i = bin_idx[(size_t)k];
                            const double dtk2 = cfg.hooks.get_gravkick_factor(cfg.hooks.user_ctx, i, cfg.ti_start + cfg.dti_l1 / 2, cfg.ti_end);
                            vx[i] += dtk2 * b_acx[(size_t)k];
                            vy[i] += dtk2 * b_acy[(size_t)k];
                            vz[i] += dtk2 * b_acz[(size_t)k];
                            ax_cur[i] = b_acx[(size_t)k]; ay_cur[i] = b_acy[(size_t)k]; az_cur[i] = b_acz[(size_t)k];
                            com_ax[i] = b_acx[(size_t)k]; com_ay[i] = b_acy[(size_t)k]; com_az[i] = b_acz[(size_t)k];
                        }
                    }
                }
            } catch(...) {
                ok_loc = 0;
            }
        }
    }

    /* Compute pre-closing velocity v_pre by inverting the exact macro closing half-kick
     * (including exact 2x2 Boris Coriolis inversion with full physical timestep & gas non-grav
     * accelerations matching core/accel.cc:shearing_sheet_coriolis_boris verbatim). */
    if(ok_loc && n_loc > 0) {
        const int64_t ti_macro_mid = cfg.ti_start + cfg.dti_l1 / 2;
        for(int i = 0; i < n_loc; ++i) {
            const double dtk_m = cfg.hooks.get_gravkick_factor(cfg.hooks.user_ctx, i, ti_macro_mid, cfg.ti_end);
            const double a_grav[3] = {ax_cur[i], ay_cur[i], az_cur[i]};
            double dv_ng[3] = {0.0, 0.0, 0.0};
            if(in.has_gas && in.has_gas[i] && cfg.hooks.eval_nongrav_gas_kick != nullptr) {
                cfg.hooks.eval_nongrav_gas_kick(cfg.hooks.user_ctx, i, ti_macro_mid, cfg.ti_end, dv_ng);
            }
            if(cfg.box_shearing) {
                const double dt_full = cfg.hooks.get_phys_dt(cfg.hooks.user_ctx, i, cfg.ti_start, cfg.ti_end);
                const double a_ng[3] = {
                    (in.has_gas && in.has_gas[i] && in.ax_ng0) ? in.ax_ng0[i] : 0.0,
                    (in.has_gas && in.has_gas[i] && in.ay_ng0) ? in.ay_ng0[i] : 0.0,
                    (in.has_gas && in.has_gas[i] && in.az_ng0) ? in.az_ng0[i] : 0.0
                };
                const double vr[3] = {vx[i], vy[i], vz[i]};
                double vp[3] = {0.0, 0.0, 0.0};
                if(!invert_boris_closing_kick(vr, a_grav, a_ng, dv_ng, dtk_m, dt_full,
                                              cfg.shearing_phi_coord, cfg.shearing_omega, vp)) {
                    diag.boris_det_rejects++;
                    ok_loc = 0;
                    break;
                }
                vpre_x[i] = vp[0]; vpre_y[i] = vp[1]; vpre_z[i] = vp[2];
            } else {
                vpre_x[i] = vx[i] - dtk_m * a_grav[0] - dv_ng[0];
                vpre_y[i] = vy[i] - dtk_m * a_grav[1] - dv_ng[1];
                vpre_z[i] = vz[i] - dtk_m * a_grav[2] - dv_ng[2];
            }
            if(dti_sub_arr[i] > 0 && dti_sub_arr[i] < cfg.dti_l1) {
                const double dtk_sub = cfg.hooks.get_gravkick_factor(
                    cfg.hooks.user_ctx, i, cfg.ti_end - dti_sub_arr[i] / 2, cfg.ti_end);
                const double ex = dtk_m - dtk_sub;
                if(!std::isfinite(ex)) {ok_loc = 0; break;}
                dtk_ex[i] = ex;
            }
        }
    }

    int ok_all = 0;
    MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, comm);
    if(!ok_all) {return false;}

    /* Commit outputs ONLY after collective all-rank success (never mutate out on abort). */
    for(int i = 0; i < n_loc; ++i) {
        if(out.x_t1)     {out.x_t1[i]     = px[i];}
        if(out.y_t1)     {out.y_t1[i]     = py[i];}
        if(out.z_t1)     {out.z_t1[i]     = pz[i];}
        if(out.v_pre_x)  {out.v_pre_x[i]  = vpre_x[i];}
        if(out.v_pre_y)  {out.v_pre_y[i]  = vpre_y[i];}
        if(out.v_pre_z)  {out.v_pre_z[i]  = vpre_z[i];}
        if(out.v_roll_x) {out.v_roll_x[i] = vx[i];}
        if(out.v_roll_y) {out.v_roll_y[i] = vy[i];}
        if(out.v_roll_z) {out.v_roll_z[i] = vz[i];}
        if(out.a_grav_x)   {out.a_grav_x[i]   = ax_cur[i];}
        if(out.a_grav_y)   {out.a_grav_y[i]   = ay_cur[i];}
        if(out.a_grav_z)   {out.a_grav_z[i]   = az_cur[i];}
        if(out.dtk_excess) {out.dtk_excess[i] = dtk_ex[i];}
        if(out.dti_sub)    {out.dti_sub[i]    = dti_sub_arr[i];}
        if(any_hermite_loc) {
            if(out.jerk_x) {out.jerk_x[i] = jx_cur[i];}
            if(out.jerk_y) {out.jerk_y[i] = jy_cur[i];}
            if(out.jerk_z) {out.jerk_z[i] = jz_cur[i];}
        }
        if(cfg.single_star_binary) {
            if(out.com_grav_x) {out.com_grav_x[i] = com_ax[i];}
            if(out.com_grav_y) {out.com_grav_y[i] = com_ay[i];}
            if(out.com_grav_z) {out.com_grav_z[i] = com_az[i];}
            if(out.comp_dx1)   {out.comp_dx1[i]   = cdx1[i];}
            if(out.comp_dy1)   {out.comp_dy1[i]   = cdy1[i];}
            if(out.comp_dz1)   {out.comp_dz1[i]   = cdz1[i];}
            if(out.comp_dvx1)  {out.comp_dvx1[i]  = cdvx1[i];}
            if(out.comp_dvy1)  {out.comp_dvy1[i]  = cdvy1[i];}
            if(out.comp_dvz1)  {out.comp_dvz1[i]  = cdvz1[i];}
        }
    }
    return true;
}

} /* namespace ml_neural_pot */

#endif /* ML_NEURAL_POTENTIAL */
