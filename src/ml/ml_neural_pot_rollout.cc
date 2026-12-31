#include "../declarations/allvars.h"
#include "../core/proto.h"

#ifdef ML_NEURAL_POTENTIAL

#include "ml_neural_pot_rollout.h"
#include "ml_engine_schema_dag.h"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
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
    if(!periodic || !(box_size > 0.0)) {return;}
    for(int d = 0; d < 3; ++d) {
        double p = pos[d];
        while(p < 0.0)       {p += box_size;}
        while(p >= box_size) {p -= box_size;}
        pos[d] = p;
    }
}

static inline void min_image_disp(const double pos[3], const double ref[3],
                                  bool periodic, double box_size, double disp[3])
{
    double dx = pos[0] - ref[0];
    double dy = pos[1] - ref[1];
    double dz = pos[2] - ref[2];
    (void)periodic;
    (void)box_size;
    NEAREST_XYZ(dx, dy, dz, -1);
    disp[0] = dx; disp[1] = dy; disp[2] = dz;
}

static bool eval_neural_accel_batch(const RolloutConfig &cfg,
                                    const double *px, const double *py, const double *pz,
                                    int n_loc, double tau_phys,
                                    double *ax_out, double *ay_out, double *az_out,
                                    uint64_t &ood_cnt, uint64_t &nonfin_cnt)
{
    if(n_loc <= 0) {return true;}
    if(!cfg.pot_lease || !cfg.frame.valid || !(cfg.frame.r0 > 0.0) || !(cfg.frame.a0 > 0.0)) {
        nonfin_cnt += (uint64_t)n_loc;
        return false;
    }
    double ref[3] = {cfg.frame.x0[0], cfg.frame.x0[1], cfg.frame.x0[2]};
    if(cfg.frame.comoving_frame && tau_phys != 0.0) {
        for(int d = 0; d < 3; ++d) {
            ref[d] += cfg.frame.v_com[d] * tau_phys + 0.5 * cfg.frame.a_com[d] * tau_phys * tau_phys;
        }
    }
    const double inv_r0 = 1.0 / cfg.frame.r0;
    const double a0     = cfg.frame.a0;
    for(int i = 0; i < n_loc; ++i) {
        const double pos[3] = {px[i], py[i], pz[i]};
        double disp[3];
        min_image_disp(pos, ref, cfg.periodic, cfg.BoxSize, disp);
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

} /* anonymous namespace */

void release_workspace(void)
{
    g_ws.release();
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
        } catch(...) {
            pre_ok_loc = 0;
        }
    }
    int pre_ok_all = 0;
    MPI_Allreduce(&pre_ok_loc, &pre_ok_all, 1, MPI_INT, MPI_LAND, comm);
    if(!pre_ok_all) {return false;}

    /* Evaluate Neural Potential at t0 to seed the symplectic KDK opening kick & check live t0 agreement. */
    int ok_loc = 1;
    double da_sq_loc = 0.0, a_sq_loc = 0.0;
    if(n_loc > 0) {
        if(!eval_neural_accel_batch(cfg, px.data(), py.data(), pz.data(), n_loc, 0.0,
                                    ax_cur.data(), ay_cur.data(), az_cur.data(),
                                    diag.ood_rejects, diag.nonfinite_rejects)) {
            ok_loc = 0;
        } else if(in.ax0 && in.ay0 && in.az0) {
            for(int i = 0; i < n_loc; ++i) {
                const double ex = ax_cur[i] - in.ax0[i];
                const double ey = ay_cur[i] - in.ay0[i];
                const double ez = az_cur[i] - in.az0[i];
                da_sq_loc += ex * ex + ey * ey + ez * ez;
                a_sq_loc  += in.ax0[i] * in.ax0[i] + in.ay0[i] * in.ay0[i] + in.az0[i] * in.az0[i];
            }
        }
    }

    /* Symplectic KDK substep loop strictly on pure on-the-fly Neural Potential -grad Phi_theta(x). */
    double tau_phys = 0.0;
    for(int sub = 0; sub < S && ok_loc; ++sub) {
        const int64_t ti_a   = cfg.ti_start + (int64_t)sub * dti_sub;
        const int64_t ti_mid = ti_a + dti_sub / 2;
        const int64_t ti_b   = ti_a + dti_sub;

        /* 1. Opening half-kick + full drift */
        for(int i = 0; i < n_loc; ++i) {
            const double dtk1 = cfg.hooks.get_gravkick_factor(cfg.hooks.user_ctx, i, ti_a, ti_mid);
            const double dtd  = cfg.hooks.get_drift_factor(cfg.hooks.user_ctx, i, ti_a, ti_b);
            double a_eff[3]   = {ax_cur[i], ay_cur[i], az_cur[i]};
            if(cfg.box_shearing && cfg.hooks.eval_shearing_coriolis_boris != nullptr) {
                const double dt_p = cfg.hooks.get_phys_dt(cfg.hooks.user_ctx, i, ti_a, ti_b);
                const double u[3] = {vx[i], vy[i], vz[i]};
                double a_cor[3]   = {0.0, 0.0, 0.0};
                bool det_ok = true;
                cfg.hooks.eval_shearing_coriolis_boris(u, a_eff, dt_p, cfg.shearing_phi_coord,
                                                       cfg.shearing_omega, a_cor, &det_ok);
                if(!det_ok) {diag.boris_det_rejects++; ok_loc = 0; break;}
                a_eff[0] += a_cor[0]; a_eff[1] += a_cor[1]; a_eff[2] += a_cor[2];
            }
            double dv_ng[3] = {0.0, 0.0, 0.0};
            if(in.has_gas && in.has_gas[i] && cfg.hooks.eval_nongrav_gas_kick != nullptr) {
                cfg.hooks.eval_nongrav_gas_kick(cfg.hooks.user_ctx, i, ti_a, ti_mid, dv_ng);
            }
            vx[i] += dtk1 * a_eff[0] + dv_ng[0];
            vy[i] += dtk1 * a_eff[1] + dv_ng[1];
            vz[i] += dtk1 * a_eff[2] + dv_ng[2];

            double pos[3] = {px[i] + dtd * vx[i], py[i] + dtd * vy[i], pz[i] + dtd * vz[i]};
            wrap_periodic_pos(pos, cfg.periodic, cfg.BoxSize);
            px[i] = pos[0]; py[i] = pos[1]; pz[i] = pos[2];
        }
        if(!ok_loc) {break;}

        /* Advance physical elapsed time tau for optional co-moving cohort frame */
        if(n_loc > 0) {
            tau_phys += cfg.hooks.get_phys_dt(cfg.hooks.user_ctx, 0, ti_a, ti_b);
        }

        /* 2. Batched GPU Neural Potential force evaluation a_theta(x_{n+1}) = -grad Phi_theta(x_{n+1}) */
        if(n_loc > 0) {
            if(!eval_neural_accel_batch(cfg, px.data(), py.data(), pz.data(), n_loc, tau_phys,
                                        ax.data(), ay.data(), az.data(),
                                        diag.ood_rejects, diag.nonfinite_rejects)) {
                ok_loc = 0;
                break;
            }
        }

        /* 3. Capture v_pre before the final closing half-kick (exact Mode B :549 -> :618 contract) */
        if(sub == S - 1) {
            for(int i = 0; i < n_loc; ++i) {
                if(out.v_pre_x) {out.v_pre_x[i] = vx[i];}
                if(out.v_pre_y) {out.v_pre_y[i] = vy[i];}
                if(out.v_pre_z) {out.v_pre_z[i] = vz[i];}
            }
        }

        /* 4. Closing half-kick */
        for(int i = 0; i < n_loc; ++i) {
            const double dtk2 = cfg.hooks.get_gravkick_factor(cfg.hooks.user_ctx, i, ti_mid, ti_b);
            double a_eff[3]   = {ax[i], ay[i], az[i]};
            if(cfg.box_shearing && cfg.hooks.eval_shearing_coriolis_boris != nullptr) {
                const double dt_p = cfg.hooks.get_phys_dt(cfg.hooks.user_ctx, i, ti_a, ti_b);
                const double u[3] = {vx[i], vy[i], vz[i]};
                double a_cor[3]   = {0.0, 0.0, 0.0};
                bool det_ok = true;
                cfg.hooks.eval_shearing_coriolis_boris(u, a_eff, dt_p, cfg.shearing_phi_coord,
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
    }

    /* Optional Hermite jerk from directional finite difference of -grad Phi_theta(x +/- eps*v). */
    if(ok_loc && cfg.hermite_active && n_loc > 0 && out.jerk_x && out.jerk_y && out.jerk_z) {
        std::vector<double> xp(n_loc), yp(n_loc), zp(n_loc), xm(n_loc), ym(n_loc), zm(n_loc);
        std::vector<double> apx(n_loc), apy(n_loc), apz(n_loc), amx(n_loc), amy(n_loc), amz(n_loc);
        const double eps_r = 1.0e-4 * cfg.frame.r0;
        std::vector<double> dt_eps(n_loc, 0.0);
        for(int i = 0; i < n_loc; ++i) {
            const double vn = std::sqrt(vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
            const double dte = (vn > 1.0e-30) ? (eps_r / vn) : 0.0;
            dt_eps[i] = dte;
            double pp[3] = {px[i] + dte * vx[i], py[i] + dte * vy[i], pz[i] + dte * vz[i]};
            double pm[3] = {px[i] - dte * vx[i], py[i] - dte * vy[i], pz[i] - dte * vz[i]};
            wrap_periodic_pos(pp, cfg.periodic, cfg.BoxSize);
            wrap_periodic_pos(pm, cfg.periodic, cfg.BoxSize);
            xp[i] = pp[0]; yp[i] = pp[1]; zp[i] = pp[2];
            xm[i] = pm[0]; ym[i] = pm[1]; zm[i] = pm[2];
        }
        uint64_t j_ood = 0ULL, j_nf = 0ULL;
        if(eval_neural_accel_batch(cfg, xp.data(), yp.data(), zp.data(), n_loc, tau_phys,
                                   apx.data(), apy.data(), apz.data(), j_ood, j_nf) &&
           eval_neural_accel_batch(cfg, xm.data(), ym.data(), zm.data(), n_loc, tau_phys,
                                   amx.data(), amy.data(), amz.data(), j_ood, j_nf)) {
            for(int i = 0; i < n_loc; ++i) {
                if(dt_eps[i] > 0.0) {
                    const double inv2dt = 0.5 / dt_eps[i];
                    out.jerk_x[i] = (apx[i] - amx[i]) * inv2dt;
                    out.jerk_y[i] = (apy[i] - amy[i]) * inv2dt;
                    out.jerk_z[i] = (apz[i] - amz[i]) * inv2dt;
                } else {
                    out.jerk_x[i] = out.jerk_y[i] = out.jerk_z[i] = 0.0;
                }
            }
        } else {
            diag.ood_rejects += j_ood;
            diag.nonfinite_rejects += j_nf;
            ok_loc = 0;
        }
    }

    /* Optional single-star binary super-stepping delegation to canonical core/ helper. */
    if(ok_loc && cfg.single_star_binary && cfg.hooks.eval_binary_superstep && n_loc > 0) {
        const double dt_tot = cfg.hooks.get_phys_dt(cfg.hooks.user_ctx, 0, cfg.ti_start, cfg.ti_end);
        for(int i = 0; i < n_loc; ++i) {
            if(in.super_timestep_flag && in.super_timestep_flag[i] != 0u &&
               in.comp_dx0 && in.comp_dy0 && in.comp_dz0 &&
               in.comp_dvx0 && in.comp_dvy0 && in.comp_dvz0) {
                double p3[3]  = {px[i], py[i], pz[i]};
                double v3[3]  = {vx[i], vy[i], vz[i]};
                double cdx[3] = {in.comp_dx0[i],  in.comp_dy0[i],  in.comp_dz0[i]};
                double cdv[3] = {in.comp_dvx0[i], in.comp_dvy0[i], in.comp_dvz0[i]};
                double acom[3] = {ax_cur[i], ay_cur[i], az_cur[i]};
                if(!cfg.hooks.eval_binary_superstep(cfg.hooks.user_ctx, i, dt_tot, p3, v3, cdx, cdv, acom)) {
                    ok_loc = 0;
                    break;
                }
                if(out.com_grav_x) {out.com_grav_x[i] = acom[0]; out.com_grav_y[i] = acom[1]; out.com_grav_z[i] = acom[2];}
                if(out.comp_dx1)   {out.comp_dx1[i]   = cdx[0];  out.comp_dy1[i]   = cdx[1];  out.comp_dz1[i]   = cdx[2];}
                if(out.comp_dvx1)  {out.comp_dvx1[i]  = cdv[0];  out.comp_dvy1[i]  = cdv[1];  out.comp_dvz1[i]  = cdv[2];}
            }
        }
    }

    int ok_all = 0;
    MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, comm);
    double da_glob[2] = {0.0, 0.0};
    double da_loc_arr[2] = {da_sq_loc, a_sq_loc};
    MPI_Allreduce(da_loc_arr, da_glob, 2, MPI_DOUBLE, MPI_SUM, comm);
    diag.da_t0_rms = (da_glob[1] > 0.0) ? std::sqrt(da_glob[0] / da_glob[1]) : 0.0;
    if(!ok_all) {return false;}

    for(int i = 0; i < n_loc; ++i) {
        if(out.x_t1)     {out.x_t1[i]     = px[i];}
        if(out.y_t1)     {out.y_t1[i]     = py[i];}
        if(out.z_t1)     {out.z_t1[i]     = pz[i];}
        if(out.v_roll_x) {out.v_roll_x[i] = vx[i];}
        if(out.v_roll_y) {out.v_roll_y[i] = vy[i];}
        if(out.v_roll_z) {out.v_roll_z[i] = vz[i];}
        if(out.a_grav_x) {out.a_grav_x[i] = ax_cur[i];}
        if(out.a_grav_y) {out.a_grav_y[i] = ay_cur[i];}
        if(out.a_grav_z) {out.a_grav_z[i] = az_cur[i];}
    }
    return true;
}

} /* namespace ml_neural_pot */

#endif /* ML_NEURAL_POTENTIAL */
