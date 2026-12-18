/* Single-Source-of-Truth Device-Resident Curl-Free Softening-Halo Field Surrogate.
 *
 * Fits the 160-parameter C^2 cubic B-spline x real-harmonic (l=0..3) scalar potential
 * directly on Kokkos::DefaultExecutionSpace using sparse 64-active-basis normal equations
 * and SSOT ml_solve_spd_cholesky_team<ML_HALO_N_PARAM>, then validates on device against holdout samples. */

#include <mpi.h>
#include <math.h>
#include <string.h>
#include <algorithm>
#include <vector>
#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "ml_device_arena.h"
#include "ml_solvers.h"
#include "ml_halo_surrogate.h"

namespace {

using ExecSpace  = Kokkos::DefaultExecutionSpace;
#if defined(KOKKOS_ENABLE_HIP)
using TeamPolicy  = Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<64, 1>>;
using RangePolicy = Kokkos::RangePolicy<ExecSpace, Kokkos::LaunchBounds<64, 1>>;
#else
using TeamPolicy  = Kokkos::TeamPolicy<ExecSpace>;
using RangePolicy = Kokkos::RangePolicy<ExecSpace>;
#endif
using TeamMember = TeamPolicy::member_type;

/* Persistent bounded device scratch pools (freed before Kokkos::finalize) */
static ml_arena::DeviceBuf1D<MLHaloSample>    g_dev_samples;
static ml_arena::DeviceBuf1D<MLHaloSurrogate> g_dev_mod;
static ml_arena::DeviceBuf1D<double>       g_dev_A;       /* 90 * 90 = 8100 doubles */
static ml_arena::DeviceBuf1D<double>       g_dev_b;       /* 90 doubles */
static ml_arena::DeviceBuf1D<double>       g_dev_y_scr;   /* 90 doubles */
static ml_arena::DeviceBuf1D<double>       g_dev_rot_scr; /* 4 doubles */
static ml_arena::DeviceBuf1D<double>       g_dev_coef;    /* 90 doubles */
static ml_arena::DeviceBuf1D<int>          g_dev_ok;      /* 2 ints: [0]=solve_ok, [1]=holdout_any_bad */
static ml_arena::DeviceBuf1D<double>       g_dev_hold_a;  /* n_hold relative force errors */
static ml_arena::DeviceBuf1D<double>       g_dev_hold_p;  /* n_hold relative potential errors */

/* Batch evaluation device pools */
static ml_arena::DeviceBuf1D<double>       g_dev_eval_dx;
static ml_arena::DeviceBuf1D<double>       g_dev_eval_phi;
static ml_arena::DeviceBuf1D<double>       g_dev_eval_a;
static ml_arena::DeviceBuf1D<double>       g_dev_eval_T;
static ml_arena::DeviceBuf1D<int>          g_dev_eval_ok;

} /* anonymous namespace */

void ml_halo_surrogate_release_device_pools(void)
{
    g_dev_samples.release();
    g_dev_mod.release();
    g_dev_A.release();
    g_dev_b.release();
    g_dev_y_scr.release();
    g_dev_rot_scr.release();
    g_dev_coef.release();
    g_dev_ok.release();
    g_dev_hold_a.release();
    g_dev_hold_p.release();
    g_dev_eval_dx.release();
    g_dev_eval_phi.release();
    g_dev_eval_a.release();
    g_dev_eval_T.release();
    g_dev_eval_ok.release();
}

bool ml_halo_surrogate_fit_and_validate(const MLHaloSample *h_samples, int n_fit, int n_hold,
                                        const double ctr[3], const double a0[3],
                                        double r_min, double r_max,
                                        double tol_a_med, double tol_a_p95,
                                        MLHaloSurrogate &out,
                                        bool fit_phi,
                                        double tol_phi_med,
                                        const double *h_hold_T_flat,
                                        double tol_T_med,
                                        int *fail_code_out)
{
    memset(&out, 0, sizeof(MLHaloSurrogate));
    if(fail_code_out) {*fail_code_out = 1;}
    if(!h_samples || n_fit < 32 || n_hold < 8 || !(r_min > 1.0e-30) || !(r_max > r_min * 1.05)) {
        return false;
    }

    const int n_tot = n_fit + n_hold;
    const double inv_log_ratio = 1.0 / log(r_max / r_min);
    const double a0x = a0 ? a0[0] : 0.0;
    const double a0y = a0 ? a0[1] : 0.0;
    const double a0z = a0 ? a0[2] : 0.0;

    /* Compute characteristic force & potential scales from fit samples (host O(n_fit), tiny n_fit ~ 96) */
    double a_med_scale = 0.0, phi_med_scale = 0.0;
    {
        std::vector<double> amags, pmags, phi_adj;
        amags.reserve(n_fit);
        pmags.reserve(n_fit);
        phi_adj.reserve(n_fit);
        for(int k = 0; k < n_fit; k++) {
            const double ax = h_samples[k].a[0] - a0x;
            const double ay = h_samples[k].a[1] - a0y;
            const double az = h_samples[k].a[2] - a0z;
            const double p_adj = h_samples[k].phi + (a0x * h_samples[k].dx[0] + a0y * h_samples[k].dx[1] + a0z * h_samples[k].dx[2]);
            const double r2 = h_samples[k].dx[0] * h_samples[k].dx[0] + h_samples[k].dx[1] * h_samples[k].dx[1] + h_samples[k].dx[2] * h_samples[k].dx[2];
            const double sw = (h_samples[k].weight > 0.0) ? h_samples[k].weight : 1.0;
            if(std::isfinite(ax) && std::isfinite(ay) && std::isfinite(az) && std::isfinite(p_adj)
               && std::isfinite(sw) && r2 >= r_min * r_min && r2 <= r_max * r_max) {
                amags.push_back(sqrt(ax*ax + ay*ay + az*az));
                phi_adj.push_back(p_adj);
                pmags.push_back(fabs(p_adj));
            }
        }
        if(amags.size() < (size_t)std::max(32, n_fit / 2) || (fit_phi && phi_adj.empty())) {return false;}
        const size_t a_mid = amags.size() / 2;
        std::nth_element(amags.begin(), amags.begin() + a_mid, amags.end());
        a_med_scale = std::max(amags[a_mid], 1.0e-30);
        if(fit_phi) {
            const size_t p_mid = phi_adj.size() / 2;
            std::nth_element(phi_adj.begin(), phi_adj.begin() + p_mid, phi_adj.end());
            out.phi0 = phi_adj[p_mid];
            pmags.clear();
            for(double p : phi_adj) {pmags.push_back(fabs(p - out.phi0));}
            const size_t pmid = pmags.size() / 2;
            std::nth_element(pmags.begin(), pmags.begin() + pmid, pmags.end());
            phi_med_scale = pmags[pmid];
        }
    }
    const bool   has_phi = fit_phi;
    const double a_floor = 0.05 * a_med_scale;
    const double r_geom = sqrt(r_min * r_max);
    const double p_floor = has_phi ? std::max(0.05 * phi_med_scale, 0.05 * a_med_scale * r_geom) : 1.0;
    double p_abs_floor = 1.0;
    if(has_phi) {
        std::vector<double> hold_phi_abs;
        hold_phi_abs.reserve(n_hold);
        for(int k = 0; k < n_hold; k++) {
            if(std::isfinite(h_samples[n_fit + k].phi)) {hold_phi_abs.push_back(fabs(h_samples[n_fit + k].phi));}
        }
        if(hold_phi_abs.empty()) {if(fail_code_out) {*fail_code_out = 3;} return false;}
        const size_t hold_mid = hold_phi_abs.size() / 2;
        std::nth_element(hold_phi_abs.begin(), hold_phi_abs.begin() + hold_mid, hold_phi_abs.end());
        p_abs_floor = 0.05 * std::max(hold_phi_abs[hold_mid], 1.0e-30);
    }
    const double phi0 = out.phi0;

    /* Ensure persistent device + pinned-host pools */
    g_dev_samples.ensure(n_tot, "ml_halo_samples_d", "ml_halo_samples_h");
    g_dev_A.ensure(ML_HALO_N_PARAM * ML_HALO_N_PARAM, "ml_halo_A_d", "ml_halo_A_h");
    g_dev_b.ensure(ML_HALO_N_PARAM, "ml_halo_b_d", "ml_halo_b_h");
    g_dev_y_scr.ensure(ML_HALO_N_PARAM, "ml_halo_y_scr_d", "ml_halo_y_scr_h");
    g_dev_rot_scr.ensure(4, "ml_halo_rot_scr_d", "ml_halo_rot_scr_h");
    g_dev_coef.ensure(ML_HALO_N_PARAM, "ml_halo_coef_d", "ml_halo_coef_h");
    g_dev_ok.ensure(2, "ml_halo_ok_d", "ml_halo_ok_h");
    g_dev_hold_a.ensure(n_hold, "ml_halo_hold_a_d", "ml_halo_hold_a_h");
    g_dev_hold_p.ensure(n_hold, "ml_halo_hold_p_d", "ml_halo_hold_p_h");

    ExecSpace exec;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    memcpy(g_dev_samples.h.data(), h_samples, (size_t)n_tot * sizeof(MLHaloSample));
    Kokkos::deep_copy(exec, Kokkos::subview(g_dev_samples.d, Kokkos::make_pair(0, n_tot)),
                      Kokkos::subview(g_dev_samples.h, Kokkos::make_pair(0, n_tot)));
    Kokkos::deep_copy(exec, g_dev_A.d, 0.0);
    Kokkos::deep_copy(exec, g_dev_b.d, 0.0);
    Kokkos::deep_copy(exec, Kokkos::subview(g_dev_ok.d, Kokkos::make_pair(0, 2)), 0);

    auto d_samps = g_dev_samples.d;
    auto d_A     = g_dev_A.d;
    auto d_b     = g_dev_b.d;
    auto d_y     = g_dev_y_scr.d;
    auto d_rot   = g_dev_rot_scr.d;
    auto d_coef  = g_dev_coef.d;
    auto d_ok    = g_dev_ok.d;
    auto d_ha    = g_dev_hold_a.d;
    auto d_hp    = g_dev_hold_p.d;

    /* 1. Assemble ML_HALO_N_PARAM x ML_HALO_N_PARAM normal equations on device with 2-level TeamPolicy:
     *    1 team per fit sample computes the ML_HALO_N_ACT active basis rows into team scratch
     *    (4 * ML_HALO_N_ACT + 8 doubles including 8 metadata doubles), then TeamThreadRange distributes
     *    all ML_HALO_N_PAIRS lower-triangle outer-product updates across team lanes. Pure math kernel:
     *    no device-side All reads. */
    using ScratchBuf = Kokkos::View<double*, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    TeamPolicy asm_pol(exec, n_fit, Kokkos::AUTO);
    asm_pol.set_scratch_size(0, Kokkos::PerTeam(ScratchBuf::shmem_size(4 * ML_HALO_N_ACT + 8)));
    Kokkos::parallel_for("ml_halo_assemble_normal", asm_pol,
        KOKKOS_LAMBDA(const TeamMember &team) {
            const int k = team.league_rank();
            ScratchBuf scr(team.team_scratch(0), 4 * ML_HALO_N_ACT + 8);
            double *phi_r = scr.data();
            double *ax_r  = phi_r + ML_HALO_N_ACT;
            double *ay_r  = ax_r  + ML_HALO_N_ACT;
            double *az_r  = ay_r  + ML_HALO_N_ACT;
            double *meta  = az_r  + ML_HALO_N_ACT; /* [0]=valid, [1]=b0, [2]=wa, [3]=wp, [4..6]=a_t, [7]=phi_t */
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                const MLHaloSample s = d_samps(k);
                int b0 = 0;
                const bool ok_r = MLHaloSurrogate::eval_basis_rows(s.dx, r_min, r_max, inv_log_ratio, b0, phi_r, ax_r, ay_r, az_r);
                const double sw = (s.weight > 0.0) ? s.weight : 1.0;
                const double ax_t = s.a[0] - a0x;
                const double ay_t = s.a[1] - a0y;
                const double az_t = s.a[2] - a0z;
                const double phi_t = s.phi + (a0x * s.dx[0] + a0y * s.dx[1] + a0z * s.dx[2]) - phi0;
                const bool fin = ok_r && isfinite(ax_t) && isfinite(ay_t) && isfinite(az_t) && isfinite(phi_t) && isfinite(sw);
                meta[0] = fin ? 1.0 : 0.0;
                meta[1] = (double)b0;
                if(fin) {
                    const double amag = sqrt(ax_t * ax_t + ay_t * ay_t + az_t * az_t);
                    const double aref = (amag > a_floor) ? amag : a_floor;
                    const double pmag = fabs(phi_t);
                    const double pref = (pmag > p_floor) ? pmag : p_floor;
                    meta[2] = sw / (aref * aref);
                    meta[3] = has_phi ? (0.25 * sw / (pref * pref)) : 0.0;
                    meta[4] = ax_t; meta[5] = ay_t; meta[6] = az_t; meta[7] = phi_t;
                }
            });
            team.team_barrier();
            if(meta[0] < 0.5) {return;}

            const int off = ((int)meta[1]) * ML_HALO_N_HARM;
            const double wa = meta[2], wp = meta[3];
            const double ax_t = meta[4], ay_t = meta[5], az_t = meta[6], phi_t = meta[7];

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_HALO_N_ACT), [&](const int i) {
                const int gi = off + i;
                const double rhs_i = wp * phi_r[i] * phi_t
                                   + wa * (ax_r[i] * ax_t + ay_r[i] * ay_t + az_r[i] * az_t);
                Kokkos::atomic_add(&d_b(gi), rhs_i);
            });
            /* Distribute all ML_HALO_N_PAIRS = 64*65/2 = 2080 lower-triangle (i, j) pairs across team threads */
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_HALO_N_PAIRS), [&](const int idx) {
                int i = (int)((sqrt(1.0 + 8.0 * (double)idx) - 1.0) * 0.5);
                while((i + 1) * (i + 2) / 2 <= idx) {i++;}
                while(i * (i + 1) / 2 > idx) {i--;}
                const int j = idx - (i * (i + 1)) / 2;
                const int gi = off + i;
                const int gj = off + j;
                const double aij = wp * phi_r[i] * phi_r[j]
                                 + wa * (ax_r[i] * ax_r[j] + ay_r[i] * ay_r[j] + az_r[i] * az_r[j]);
                Kokkos::atomic_add(&d_A(gi * ML_HALO_N_PARAM + gj), aij);
            });
        });

    /* 2. Symmetrize lower triangle -> full, add Tikhonov ridge (1e-6 * mean diag), and solve
     *    via SSOT ml_solve_spd_cholesky_team<ML_HALO_N_PARAM> on device. */
    TeamPolicy solve_pol(exec, 1, Kokkos::AUTO);
    Kokkos::parallel_for("ml_halo_cholesky_solve", solve_pol, KOKKOS_LAMBDA(const TeamMember &team) {
        double trace = 0.0;
        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, ML_HALO_N_PARAM), [&](const int i, double &lsum) {
            lsum += d_A(i * ML_HALO_N_PARAM + i);
        }, trace);
        team.team_barrier();
        const double mean_diag = (trace > 1.0e-30) ? (trace / (double)ML_HALO_N_PARAM) : 1.0;
        const double reg_lo = 1.0e-6 * mean_diag;
        const double reg_l3 = 1.0e-2 * mean_diag; /* spectral Tikhonov ridge on l=3 octupole modes (damps 2nd-deriv noise while keeping clumpy-halo octupole capacity on the full 7-segment radial grid) */
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_HALO_N_PARAM), [&](const int i) {
            const int harm = i % ML_HALO_N_HARM;
            d_A(i * ML_HALO_N_PARAM + i) += (harm >= 9) ? reg_l3 : reg_lo;
            for(int j = 0; j < i; j++) {
                d_A(j * ML_HALO_N_PARAM + i) = d_A(i * ML_HALO_N_PARAM + j);
            }
        });
        team.team_barrier();
        const bool ok = ml_solve_spd_cholesky_team<ML_HALO_N_PARAM>(
            team, d_A.data(), d_b.data(), d_rot.data(), d_y.data(), d_coef.data(), /*cond_max=*/1.0e8);
        Kokkos::single(Kokkos::PerTeam(team), [&]() { d_ok(0) = ok ? 1 : 0; });
    });

    /* Pinned D2H staging (Codex P1-4) */
    Kokkos::deep_copy(exec, Kokkos::subview(g_dev_ok.h, Kokkos::make_pair(0, 1)),
                      Kokkos::subview(d_ok, Kokkos::make_pair(0, 1)));
    Kokkos::deep_copy(exec, Kokkos::subview(g_dev_coef.h, Kokkos::make_pair(0, ML_HALO_N_PARAM)),
                      Kokkos::subview(d_coef, Kokkos::make_pair(0, ML_HALO_N_PARAM)));
    exec.fence();
    if(!g_dev_ok.h(0)) {if(fail_code_out) {*fail_code_out = 2;} return false;}
    memcpy(out.c, g_dev_coef.h.data(), (size_t)ML_HALO_N_PARAM * sizeof(double));

    if(ctr) {out.ctr[0] = ctr[0]; out.ctr[1] = ctr[1]; out.ctr[2] = ctr[2];}
    out.a0[0] = a0x; out.a0[1] = a0y; out.a0[2] = a0z;
    out.r_min = r_min;
    out.r_max = r_max;
    out.inv_log_ratio = inv_log_ratio;
    out.valid = 1; /* temporarily mark valid for on-device holdout evaluation */

    /* 3. On-device holdout validation over h_samples[n_fit .. n_fit + n_hold - 1]
     *    Strict fail-closed gate (Codex P0-1): ANY failed eval or nonfinite reference,
     *    prediction, tidal component, or computed error sets d_ok(1) = 1 and rejects the fit. */
    g_dev_mod.ensure(1, "ml_halo_mod_d", "ml_halo_mod_h");
    g_dev_mod.h(0) = out;
    g_dev_mod.copy_to_device(exec, 1);
    auto d_mod = g_dev_mod.d;
    Kokkos::parallel_for("ml_halo_holdout_eval", RangePolicy(exec, 0, n_hold),
        KOKKOS_LAMBDA(const int hk) {
            const MLHaloSurrogate &mod = d_mod(0);
            const MLHaloSample s = d_samps(n_fit + hk);
            double phi_p = 0.0, a_p[3] = {0,0,0}, T_p[3][3] = {{0}};
            const bool eval_ok = mod.eval_phi_a_T_dev(s.dx, phi_p, a_p, T_p);
            bool all_fin = eval_ok && isfinite(phi_p) && isfinite(s.phi)
                        && isfinite(a_p[0]) && isfinite(a_p[1]) && isfinite(a_p[2])
                        && isfinite(s.a[0]) && isfinite(s.a[1]) && isfinite(s.a[2]);
            for(int d1 = 0; d1 < 3 && all_fin; d1++) {
                for(int d2 = 0; d2 < 3; d2++) {
                    if(!isfinite(T_p[d1][d2])) {all_fin = false; break;}
                }
            }
            if(!all_fin) {
                Kokkos::atomic_store(&d_ok(1), 1);
                d_ha(hk) = 1.0e30;
                d_hp(hk) = 1.0e30;
                return;
            }
            const double rx = a_p[0] - s.a[0];
            const double ry = a_p[1] - s.a[1];
            const double rz = a_p[2] - s.a[2];
            const double amag = sqrt(s.a[0]*s.a[0] + s.a[1]*s.a[1] + s.a[2]*s.a[2]);
            const double ea = sqrt(rx*rx + ry*ry + rz*rz) / ((amag > a_floor) ? amag : a_floor);
            const double pden = (fabs(s.phi) > p_abs_floor) ? fabs(s.phi) : p_abs_floor;
            const double ep = has_phi ? (fabs(phi_p - s.phi) / pden) : 0.0;
            if(!isfinite(ea) || !isfinite(ep)) {
                Kokkos::atomic_store(&d_ok(1), 1);
                d_ha(hk) = 1.0e30;
                d_hp(hk) = 1.0e30;
                return;
            }
            d_ha(hk) = ea;
            d_hp(hk) = ep;
        });

    Kokkos::deep_copy(exec, Kokkos::subview(g_dev_ok.h, Kokkos::make_pair(1, 2)),
                      Kokkos::subview(d_ok, Kokkos::make_pair(1, 2)));
    Kokkos::deep_copy(exec, Kokkos::subview(g_dev_hold_a.h, Kokkos::make_pair(0, n_hold)),
                      Kokkos::subview(d_ha, Kokkos::make_pair(0, n_hold)));
    Kokkos::deep_copy(exec, Kokkos::subview(g_dev_hold_p.h, Kokkos::make_pair(0, n_hold)),
                      Kokkos::subview(d_hp, Kokkos::make_pair(0, n_hold)));
    exec.fence();

    if(g_dev_ok.h(1) != 0) {
        out.valid = 0;
        out.holdout_a_med = 1.0e30;
        out.holdout_a_p95 = 1.0e30;
        out.holdout_phi_med = 1.0e30;
        if(fail_code_out) {*fail_code_out = 3;}
        return false;
    }

    std::vector<double> ha(g_dev_hold_a.h.data(), g_dev_hold_a.h.data() + n_hold);
    std::vector<double> hp(g_dev_hold_p.h.data(), g_dev_hold_p.h.data() + n_hold);
    std::sort(ha.begin(), ha.end());
    std::sort(hp.begin(), hp.end());
    out.holdout_a_med   = ha[n_hold / 2];
    out.holdout_a_p95   = ha[std::min(n_hold - 1, (int)(0.95 * (double)n_hold))];
    out.holdout_phi_med = hp[n_hold / 2];

    bool passed = std::isfinite(out.holdout_a_med) && std::isfinite(out.holdout_a_p95)
               && std::isfinite(out.holdout_phi_med)
               && (out.holdout_a_med <= tol_a_med) && (out.holdout_a_p95 <= tol_a_p95)
               && (!has_phi || out.holdout_phi_med <= tol_phi_med);
    int fail_code = 0;
    if(!std::isfinite(out.holdout_a_med) || !std::isfinite(out.holdout_a_p95)) {fail_code = 3;}
    else if(out.holdout_a_med > tol_a_med || out.holdout_a_p95 > tol_a_p95) {fail_code = 4;}
    else if(has_phi && out.holdout_phi_med > tol_phi_med) {fail_code = 5;}
    if(passed && h_hold_T_flat != nullptr) {
        /* Explicit tidal tensor holdout validation (Codex P0-1): verify median relative Frobenius error */
        std::vector<double> t_norms(n_hold, 0.0);
        for(int hk = 0; hk < n_hold; hk++) {
            double n2 = 0.0;
            for(int q = 0; q < 9; q++) {
                const double v = h_hold_T_flat[9 * hk + q];
                if(!std::isfinite(v)) {passed = false; break;}
                n2 += v * v;
            }
            t_norms[hk] = sqrt(n2);
        }
        if(passed) {
            std::vector<double> tn_sort = t_norms;
            std::nth_element(tn_sort.begin(), tn_sort.begin() + n_hold / 2, tn_sort.end());
            const double t_floor = 0.05 * std::max(tn_sort[n_hold / 2], 1.0e-30);
            std::vector<double> ht(n_hold, 1.0e30);
            for(int hk = 0; hk < n_hold; hk++) {
                double phi_p = 0.0, a_p[3] = {0.0, 0.0, 0.0}, T_p[3][3] = {{0.0}};
                if(!out.eval_phi_a_T_dev(h_samples[n_fit + hk].dx, phi_p, a_p, T_p)) {passed = false; break;}
                double d2 = 0.0;
                for(int r1 = 0; r1 < 3; r1++) {
                    for(int r2 = 0; r2 < 3; r2++) {
                        const double diff = T_p[r1][r2] - h_hold_T_flat[9 * hk + 3 * r1 + r2];
                        if(!std::isfinite(diff)) {passed = false; break;}
                        d2 += diff * diff;
                    }
                }
                if(!passed) {break;}
                ht[hk] = sqrt(d2) / std::max(t_norms[hk], t_floor);
            }
            if(passed) {
                std::nth_element(ht.begin(), ht.begin() + n_hold / 2, ht.end());
                if(!(ht[n_hold / 2] <= tol_T_med)) {passed = false; fail_code = 6;}
            }
        }
    }
    out.valid = passed ? 1 : 0;
    if(passed) {out.generation = 1;}
    if(fail_code_out) {*fail_code_out = passed ? 0 : ((fail_code != 0) ? fail_code : 3);}
    return passed;
}

void ml_halo_surrogate_eval_batch_device(const MLHaloSurrogate &model,
                                         const double *h_dx_flat, int n_pts,
                                         double *h_phi_out, double *h_a_out_flat,
                                         double *h_T_out_flat, int *h_ok_out)
{
    if(!h_dx_flat || n_pts <= 0) {return;}
    g_dev_eval_dx.ensure(3 * n_pts, "ml_halo_eval_dx_d", "ml_halo_eval_dx_h");
    g_dev_eval_phi.ensure(n_pts, "ml_halo_eval_phi_d", "ml_halo_eval_phi_h");
    g_dev_eval_a.ensure(3 * n_pts, "ml_halo_eval_a_d", "ml_halo_eval_a_h");
    g_dev_eval_T.ensure(9 * n_pts, "ml_halo_eval_T_d", "ml_halo_eval_T_h");
    g_dev_eval_ok.ensure(n_pts, "ml_halo_eval_ok_d", "ml_halo_eval_ok_h");

    ExecSpace exec;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    memcpy(g_dev_eval_dx.h.data(), h_dx_flat, (size_t)(3 * n_pts) * sizeof(double));
    Kokkos::deep_copy(exec, Kokkos::subview(g_dev_eval_dx.d, Kokkos::make_pair(0, 3 * n_pts)),
                      Kokkos::subview(g_dev_eval_dx.h, Kokkos::make_pair(0, 3 * n_pts)));

    auto d_dx  = g_dev_eval_dx.d;
    auto d_phi = g_dev_eval_phi.d;
    auto d_a   = g_dev_eval_a.d;
    auto d_T   = g_dev_eval_T.d;
    auto d_ok  = g_dev_eval_ok.d;

    g_dev_mod.ensure(1, "ml_halo_mod_d", "ml_halo_mod_h");
    g_dev_mod.h(0) = model;
    g_dev_mod.copy_to_device(exec, 1);
    auto d_mod = g_dev_mod.d;
    Kokkos::parallel_for("ml_halo_eval_batch", RangePolicy(exec, 0, n_pts),
        KOKKOS_LAMBDA(const int i) {
            const MLHaloSurrogate &mod = d_mod(0);
            const double dx[3] = {d_dx(3*i + 0), d_dx(3*i + 1), d_dx(3*i + 2)};
            double phi = 0.0, a[3] = {0,0,0}, T[3][3] = {{0}};
            const bool ok = mod.eval_phi_a_T_dev(dx, phi, a, T);
            d_ok(i) = ok ? 1 : 0;
            d_phi(i) = phi;
            for(int d = 0; d < 3; d++) {d_a(3*i + d) = a[d];}
            for(int d1 = 0; d1 < 3; d1++)
                for(int d2 = 0; d2 < 3; d2++)
                    d_T(9*i + 3*d1 + d2) = T[d1][d2];
        });

    /* Pinned D2H staging (Codex P1-4) */
    if(h_phi_out) {
        Kokkos::deep_copy(exec, Kokkos::subview(g_dev_eval_phi.h, Kokkos::make_pair(0, n_pts)),
                          Kokkos::subview(d_phi, Kokkos::make_pair(0, n_pts)));
    }
    if(h_a_out_flat) {
        Kokkos::deep_copy(exec, Kokkos::subview(g_dev_eval_a.h, Kokkos::make_pair(0, 3 * n_pts)),
                          Kokkos::subview(d_a, Kokkos::make_pair(0, 3 * n_pts)));
    }
    if(h_T_out_flat) {
        Kokkos::deep_copy(exec, Kokkos::subview(g_dev_eval_T.h, Kokkos::make_pair(0, 9 * n_pts)),
                          Kokkos::subview(d_T, Kokkos::make_pair(0, 9 * n_pts)));
    }
    if(h_ok_out) {
        Kokkos::deep_copy(exec, Kokkos::subview(g_dev_eval_ok.h, Kokkos::make_pair(0, n_pts)),
                          Kokkos::subview(d_ok, Kokkos::make_pair(0, n_pts)));
    }
    exec.fence();
    if(h_phi_out)    {memcpy(h_phi_out,    g_dev_eval_phi.h.data(), (size_t)n_pts * sizeof(double));}
    if(h_a_out_flat) {memcpy(h_a_out_flat, g_dev_eval_a.h.data(),   (size_t)(3 * n_pts) * sizeof(double));}
    if(h_T_out_flat) {memcpy(h_T_out_flat, g_dev_eval_T.h.data(),   (size_t)(9 * n_pts) * sizeof(double));}
    if(h_ok_out)     {memcpy(h_ok_out,     g_dev_eval_ok.h.data(),  (size_t)n_pts * sizeof(int));}
}
